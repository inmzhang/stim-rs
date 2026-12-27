#include "stim-cxx/include/stim_rs_bridge.h"
#include "stim-cxx/src/lib.rs.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <stdexcept>
#include <utility>

#include "stim/io/measure_record_reader.h"
#include "stim/io/measure_record_writer.h"
#include "stim/io/raii_file.h"
#include "stim/io/stim_data_formats.h"
#include "stim/simulators/frame_simulator_util.h"
#include "stim/simulators/measurements_to_detection_events.h"

namespace stimrs::bridge {
constexpr auto DETECTIONS = stim::FrameSimulatorMode::STORE_DETECTIONS_TO_MEMORY;
constexpr auto MEASUREMENTS = stim::FrameSimulatorMode::STORE_MEASUREMENTS_TO_MEMORY;
using Word = stim::bitword<W>;
using Bytes = rust::Vec<std::uint8_t>;
using Input = rust::Slice<const std::uint8_t>;
using Table = stim::simd_bit_table<W>;
using Bits = stim::simd_bits<W>;
using Format = stim::SampleFormat;

// Stim multiplies the padded dimensions in bits before allocating its table.
void check_shape(std::uint64_t rows, std::uint64_t cols) {
  if (rows > SIZE_MAX - 256 || cols > SIZE_MAX - 256 || rows + 256 > SIZE_MAX / (cols + 256)) {
    throw std::invalid_argument("Stim bit table dimensions overflow");
  }
}

static void check_batch(std::uint64_t shots, const stim::CircuitStats &stats) {
  check_shape(shots, std::max({stats.num_measurements, stats.num_detectors, stats.num_observables,
                               std::uint64_t(stats.num_qubits), std::uint64_t(stats.max_lookback)}));
}

stim::CircuitStats checked_stats(const stim::Circuit &circuit) {
  auto stats = circuit.compute_stats();
  // Stim's per-instruction addition can wrap after a saturated repeat.
  if (!circuit.blocks.empty()) stats.num_measurements = circuit.count_measurements();
  check_batch(0, stats);
  return stats;
}

static size_t check_input(Input input, std::uint64_t shots, std::uint64_t bits) {
  check_shape(shots, bits);
  size_t stride = (bits + 7) / 8;
  if (input.size() != shots * stride) {
    throw std::invalid_argument("Packed input length must equal shots * ceil(bits per shot / 8)");
  }
  return stride;
}

void copy_row(uint8_t *dst, const uint8_t *src, size_t bits) {
  if (!bits) return;
  size_t stride = (bits + 7) / 8;
  std::memcpy(dst, src, stride);
  if (bits % 8) {
    dst[stride - 1] &= (1u << (bits % 8)) - 1;
  }
}

rust::Vec<std::uint8_t> packed_bits(
    const stim::simd_bits<W> &bits,
    size_t num_bits) {
  auto result = zeroed_bytes((num_bits + 7) / 8);
  copy_row(result.data(), bits.u8, num_bits);
  return result;
}

BitTableData bit_table_to_data(
    const stim::simd_bit_table<W> &table,
    size_t rows,
    size_t cols,
    bool bit_packed,
    bool transpose) {
  if (cols && rows > PTRDIFF_MAX / cols) throw std::length_error("Bit table dimensions overflow");
  BitTableData out{
      .data = {},
      .rows = transpose ? cols : rows,
      .cols = transpose ? rows : cols,
      .bit_packed = bit_packed,
  };
  if (bit_packed) {
    out.data = transpose ? packed_columns(table, cols, rows)
                         : packed_rows(table, rows, cols);
  } else if (rows && cols) {
    out.data.reserve(rows * cols);
    auto *dst = out.data.data();
    for (size_t r = 0; r < rows; ++r) {
      auto row = table[r];
      for (size_t c = 0; c < cols; ++c) dst[transpose ? c * rows + r : r * cols + c] = row[c];
    }
    set_filled_len(out.data, rows * cols);
  }
  return out;
}

Bytes packed_rows(const Table &rows, size_t shots, size_t bits) {
  if (!bits || !shots) return {};
  size_t stride = (bits + 7) / 8;
  Bytes output;
  output.reserve(shots * stride);
  auto *dst = output.data();
  for (size_t s = 0; s < shots; ++s) {
    copy_row(dst + s * stride, rows[s].u8, bits);
  }
  set_filled_len(output, shots * stride);
  return output;
}

namespace {
struct Columns {
  const Table &table;
  size_t count;
  size_t start = 0;
};

// Transpose one W-by-W tile at a time. A tile can span a detector/observable
// boundary, so concatenated records never acquire padding in the middle.
Bytes packed(size_t shots, std::initializer_list<Columns> parts, const Bits *reference = nullptr) {
  size_t bits = 0;
  for (auto &part : parts) bits += part.count;
  if (!bits || !shots) return {};
  size_t stride = (bits + 7) / 8;
  Bytes output;
  output.reserve(shots * stride);
  auto *dst = output.data();
  Word tile[W];
  for (size_t s = 0; s < shots; s += W) {
    size_t height = std::min(W, shots - s);
    size_t used = 0;
    size_t written = 0;
    for (auto &part : parts) {
      for (size_t b = 0; b < part.count;) {
        size_t take = std::min(W - used, part.count - b);
        for (size_t k = 0; k < take; ++k) {
          tile[used + k] = part.table[part.start + b + k].ptr_simd[s / W];
        }
        used += take;
        b += take;
        if (used < W && written + used < bits) continue;
        Word::inplace_transpose_square(tile, 1);
        Word flip = reference ? reference->ptr_simd[written / W] : Word{};
        for (size_t k = 0; k < height; ++k) {
          auto row = tile[k] ^ flip;
          auto *out = dst + (s + k) * stride + written / 8;
          if (used == W) std::memcpy(out, row.u8, W / 8);
          else copy_row(out, row.u8, used);
        }
        written += used;
        used = 0;
      }
    }
  }
  set_filled_len(output, shots * stride);
  return output;
}

Table to_columns(Input input, std::uint64_t shots, std::uint64_t bits) {
  auto stride = check_input(input, shots, bits);
  Table columns(bits, shots);
  if (!bits || !shots) return columns;
  Word tile[W];
  for (size_t s = 0; s < shots; s += W) {
    size_t height = std::min<size_t>(W, shots - s);
    for (size_t b = 0; b < bits; b += W) {
      size_t width = std::min<size_t>(W, bits - b);
      for (size_t k = 0; k < height; ++k) {
        auto *src = input.data() + (s + k) * stride + b / 8;
        std::memcpy(tile[k].u8, src, (width + 7) / 8);
      }
      std::fill(tile + height, tile + W, Word{});
      Word::inplace_transpose_square(tile, 1);
      for (size_t k = 0; k < width; ++k) columns[b + k].ptr_simd[s / W] = tile[k];
    }
  }
  return columns;
}

std::string_view path(rust::Str name, bool optional = false) {
  std::string_view value(name.data(), name.size());
  if ((!optional && value.empty()) || value.find('\0') != std::string_view::npos) {
    throw std::invalid_argument("Expected a non-empty path without NUL bytes");
  }
  return value;
}

std::filesystem::path native_path(std::string_view name) {
#ifdef _WIN32
  return std::filesystem::path(std::u8string_view(reinterpret_cast<const char8_t *>(name.data()), name.size()));
#else
  return std::filesystem::path(name);
#endif
}

stim::RaiiFile open_file(std::string_view name, const char *mode) {
#ifdef _WIN32
  if (name.empty()) return stim::RaiiFile(nullptr);
  auto *file = _wfopen(native_path(name).c_str(), *mode == 'r' ? L"rb" : L"wb");
  if (!file) throw std::invalid_argument("Failed to open '" + std::string(name) + "'");
  return stim::RaiiFile(file);
#else
  return stim::RaiiFile(name, mode);
#endif
}

void distinct_paths(std::initializer_list<std::string_view> paths) {
  std::vector<std::filesystem::path> seen;
  for (auto name : paths) {
    if (name.empty()) continue;
    std::error_code error;
    auto file = std::filesystem::absolute(native_path(name), error);
    if (!error) file = std::filesystem::weakly_canonical(file, error);
    if (error) throw std::invalid_argument("Cannot resolve file path: " + std::string(name));
    for (const auto &prior : seen) {
      if (file == prior || std::filesystem::equivalent(file, prior, error)) {
        throw std::invalid_argument("Input and output files must be distinct");
      }
    }
    seen.push_back(std::move(file));
  }
}

Format format(rust::Str name, std::uint64_t shots = 0) {
  if (shots > SIZE_MAX) throw std::length_error("Shot count exceeds size_t");
  const auto &formats = stim::format_name_to_enum_map();
  auto it = formats.find(std::string_view(name.data(), name.size()));
  if (it == formats.end()) throw std::invalid_argument("Unrecognized shot data format");
  if (it->second.id == Format::SAMPLE_FORMAT_PTB64 && shots % 64) {
    throw std::invalid_argument("shots must be a multiple of 64 to use ptb64 format.");
  }
  return it->second.id;
}

void finish(const stim::RaiiFile &out) {
  if (out.f && (std::fflush(out.f) != 0 || std::ferror(out.f))) {
    throw std::runtime_error("Failed to write shot data");
  }
}

size_t row_bits(std::uint64_t m, std::uint64_t d, std::uint64_t o) {
  if (m > SIZE_MAX || d > SIZE_MAX - m || o > SIZE_MAX - m - d) {
    throw std::invalid_argument("Shot data width overflow");
  }
  check_shape(1, m + d + o);
  return m + d + o;
}

Bits reference(const stim::Circuit &circuit, bool skip) {
  check_record_lookbacks(circuit);
  auto bits = circuit.count_measurements();
  check_shape(1, bits);
  if (skip) return Bits(bits);
  auto n = circuit.count_qubits();
  check_shape(n, n);
  return stim::TableauSimulator<W>::reference_sample_circuit(circuit);
}

}  // namespace

Bytes packed_columns(const Table &columns, size_t shots, size_t bits) {
  return packed(shots, {{columns, bits}});
}

BitTableData read_shot_data_file_packed(
    rust::Str filepath, rust::Str format_name, std::uint64_t m, std::uint64_t d, std::uint64_t o) {
  size_t bits = row_bits(m, d, o);
  size_t stride = (bits + 7) / 8;
  auto file = open_file(path(filepath), "rb");
  auto reader = stim::MeasureRecordReader<W>::make(file.f, format(format_name), m, d, o);
  Bits buffer(bits);
  BitTableData output{{}, 0, bits, true};
  std::array<uint8_t, 64 * 1024> chunk;
  size_t used = 0;
  while (reader->start_and_read_entire_record(buffer)) {
    ++output.rows;
    if (!stride) continue;
    if (bits % 8) buffer.u8[stride - 1] &= (1u << (bits % 8)) - 1;
    if (stride > chunk.size()) {
      append_bytes(output.data, {buffer.u8, stride});
      continue;
    }
    if (used + stride > chunk.size()) {
      append_bytes(output.data, {chunk.data(), used});
      used = 0;
    }
    std::memcpy(chunk.data() + used, buffer.u8, stride);
    used += stride;
  }
  if (used) append_bytes(output.data, {chunk.data(), used});
  if (std::ferror(file.f)) throw std::runtime_error("Failed to read shot data");
  return output;
}

void write_shot_data_file_bit_packed(
    Input data, std::uint64_t shots, rust::Str filepath, rust::Str format_name,
    std::uint64_t m, std::uint64_t d, std::uint64_t o) {
  auto type = format(format_name, shots);
  size_t bits = row_bits(m, d, o);
  size_t stride = check_input(data, shots, bits);
  auto file = open_file(path(filepath), "wb");
  if (type == Format::SAMPLE_FORMAT_PTB64) {
    stim::write_table_data(file.f, shots, bits, Bits(0), to_columns(data, shots, bits), type, 'M', 'M', 0);
  } else {
    auto writer = stim::MeasureRecordWriter::make(file.f, type);
    for (size_t s = 0; s < shots; ++s) {
      auto row = data.data() + s * stride;
      if (type == Format::SAMPLE_FORMAT_DETS) {
        auto write_section = [&](char kind, size_t first, size_t end) {
          writer->begin_result_type(kind);
          for (size_t k = first; k < end; ++k) writer->write_bit((row[k / 8] >> (k % 8)) & 1);
        };
        write_section('M', 0, m);
        write_section('D', m, m + d);
        write_section('L', m + d, bits);
      } else {
        writer->write_bytes({row, row + bits / 8});
        for (size_t k = bits / 8 * 8; k < bits; ++k) {
          writer->write_bit((row[k / 8] >> (k % 8)) & 1);
        }
      }
      writer->write_end();
    }
  }
  finish(file);
}

std::unique_ptr<MeasurementSamplerHandle> circuit_compile_sampler(
    const CircuitHandle &handle, bool skip, std::uint64_t seed) {
  return std::make_unique<MeasurementSamplerHandle>(reference(handle.get(), skip), handle.get(), seed);
}

std::unique_ptr<MeasurementSamplerHandle> circuit_compile_sampler_with_reference(
    const CircuitHandle &handle, Input input, std::uint64_t seed) {
  check_record_lookbacks(handle.get());
  auto bits = handle.get().count_measurements();
  check_input(input, 1, bits);
  Bits ref(bits);
  if (bits) copy_row(ref.u8, input.data(), bits);
  return std::make_unique<MeasurementSamplerHandle>(std::move(ref), handle.get(), seed);
}

MeasurementSamplerHandle::MeasurementSamplerHandle(Bits ref, const stim::Circuit &circuit, std::uint64_t seed)
    : reference_(std::move(ref)), circuit_(circuit), stats_(checked_stats(circuit)),
      simulator_(stats_, MEASUREMENTS, 0, std::mt19937_64(seed)) {}

std::uint64_t MeasurementSamplerHandle::num_measurements() const {
  return stats_.num_measurements;
}

Bytes MeasurementSamplerHandle::sample_bit_packed(std::uint64_t shots) {
  check_batch(shots, stats_);
  if (!shots) return {};
  simulator_.configure_for(stats_, MEASUREMENTS, shots);
  simulator_.reset_all();
  simulator_.last_correlated_error_occurred.clear();
  simulator_.do_circuit(circuit_);
  return packed(shots, {{simulator_.m_record.storage, static_cast<size_t>(num_measurements())}}, &reference_);
}

void MeasurementSamplerHandle::sample_write(std::uint64_t shots, rust::Str filepath, rust::Str name) {
  auto type = format(name, shots);
  auto out = open_file(path(filepath), "wb");
  stim::sample_batch_measurements_writing_results_to_disk<W>(circuit_, reference_, shots, out.f, type, simulator_.rng);
  finish(out);
}

std::unique_ptr<DetectorSamplerHandle> circuit_compile_detector_sampler(
    const CircuitHandle &handle, std::uint64_t seed) {
  check_record_lookbacks(handle.get());
  return std::make_unique<DetectorSamplerHandle>(handle.get(), seed);
}

DetectorSamplerHandle::DetectorSamplerHandle(const stim::Circuit &circuit, std::uint64_t seed)
    : circuit_(circuit), stats_(checked_stats(circuit)), simulator_(stats_, DETECTIONS, 0, std::mt19937_64(seed)) {}

std::uint64_t DetectorSamplerHandle::num_detectors() const {
  return stats_.num_detectors;
}

std::uint64_t DetectorSamplerHandle::num_observables() const {
  return stats_.num_observables;
}

DetectorSampleBatch DetectorSamplerHandle::sample_packed(std::uint64_t shots, ObservableMode mode) {
  check_batch(shots, stats_);
  if (!shots) return {};
  simulator_.configure_for(stats_, DETECTIONS, shots);
  simulator_.reset_all();
  simulator_.last_correlated_error_occurred.clear();
  simulator_.do_circuit(circuit_);
  const auto &dets = simulator_.det_record.storage;
  const auto &obs = simulator_.obs_record;
  size_t d = num_detectors();
  size_t o = num_observables();
  if (mode == ObservableMode::Prepend || mode == ObservableMode::Append || mode == ObservableMode::SeparateAndAppend) {
    check_shape(shots, d + o);
    if (mode == ObservableMode::Prepend) return {packed(shots, {{obs, o}, {dets, d}}), {}};
    return {packed(shots, {{dets, d}, {obs, o}}),
            mode == ObservableMode::SeparateAndAppend ? packed_columns(obs, shots, o) : Bytes{}};
  }
  return {
      mode == ObservableMode::Only ? Bytes{} : packed_columns(dets, shots, d),
      mode == ObservableMode::Omit ? Bytes{} : packed_columns(obs, shots, o),
  };
}

void DetectorSamplerHandle::sample_write(
    std::uint64_t shots, rust::Str dets_path, rust::Str dets_format, rust::Str obs_path,
    rust::Str obs_format, bool prepend, bool append) {
  if (prepend + append + !obs_path.empty() > 1) {
    throw std::invalid_argument("Choose only one observable output mode");
  }
  auto dets_name = path(dets_path);
  auto obs_name = path(obs_path, true);
  auto type = format(dets_format, shots);
  auto obs_type = format(obs_format, obs_name.empty() ? 0 : shots);
  distinct_paths({dets_name, obs_name});
  auto out = open_file(dets_name, "wb");
  auto obs = open_file(obs_name, "wb");
  stim::sample_batch_detection_events_writing_results_to_disk<W>(
      circuit_, shots, prepend, append, out.f, type, simulator_.rng, obs.f, obs_type);
  finish(out);
  finish(obs);
}

std::unique_ptr<DemSamplerHandle> detector_error_model_compile_sampler(
    const DetectorErrorModelHandle &handle, std::uint64_t seed) {
  const auto &model = handle.get();
  auto stats = check_dem_sizes(model);
  check_shape(1024, std::max({model.count_detectors(), model.count_observables(), stats.errors}));
  // With fewer than one set bit per cache line, scattering errors beats a dense transpose.
  return std::make_unique<DemSamplerHandle>(model, seed, stats.expected_errors * 512 < stats.errors);
}

DemSamplerHandle::DemSamplerHandle(const stim::DetectorErrorModel &model, std::uint64_t seed, bool sparse_errors)
    : sampler_(model, std::mt19937_64(seed), 1024), sparse_errors_(sparse_errors) {}

static Bytes pack_sparse_errors(const Table &table, size_t shots, size_t errors) {
  const size_t stride = (errors + 7) / 8;
  Bytes result = zeroed_bytes(shots * stride);
  auto *dst = result.data();
  for (size_t e = 0; e < errors; ++e) {
    auto row = table[e];
    row.for_each_set_bit([&](size_t s) {
      if (s < shots) dst[s * stride + e / 8] |= 1u << (e % 8);
    });
  }
  return result;
}

std::uint64_t DemSamplerHandle::num_detectors() const {
  return sampler_.num_detectors;
}

std::uint64_t DemSamplerHandle::num_observables() const {
  return sampler_.num_observables;
}

std::uint64_t DemSamplerHandle::num_errors() const {
  return sampler_.num_errors;
}

DemSampleBatch DemSamplerHandle::sample_packed(
    std::uint64_t shots, Input errors, bool replay, bool return_errors) {
  check_shape(shots, std::max({num_detectors(), num_observables(), num_errors()}));
  if (replay) check_input(errors, shots, num_errors());
  // A zero stripe count would leave the next streaming write unable to advance.
  if (!shots) return {};
  sampler_.set_min_stripes(shots);
  if (replay) sampler_.err_buffer = to_columns(errors, shots, num_errors());
  sampler_.resample(replay);
  Bytes error_records;
  if (return_errors) {
    error_records = sparse_errors_ && !replay
        ? pack_sparse_errors(sampler_.err_buffer, shots, num_errors())
        : packed_columns(sampler_.err_buffer, shots, num_errors());
  }
  return {
      packed_columns(sampler_.det_buffer, shots, num_detectors()),
      packed_columns(sampler_.obs_buffer, shots, num_observables()),
      std::move(error_records),
  };
}

void DemSamplerHandle::sample_write(
    std::uint64_t shots, rust::Str dets_path, rust::Str dets_format,
    rust::Str obs_path, rust::Str obs_format, rust::Str err_path, rust::Str err_format,
    bool write_errors, rust::Str replay_path, rust::Str replay_format, bool replay) {
  auto dets_name = path(dets_path, true);
  auto obs_name = path(obs_path, true);
  auto type = format(dets_format, dets_name.empty() ? 0 : shots);
  auto obs_type = format(obs_format, obs_name.empty() ? 0 : shots);
  auto err_type = format(err_format, write_errors ? shots : 0);
  auto replay_type = format(replay_format, replay ? shots : 0);
  auto err = write_errors ? path(err_path) : std::string_view{};
  auto input = replay ? path(replay_path) : std::string_view{};
  distinct_paths({dets_name, obs_name, err, input});
  auto replay_file = open_file(input, "rb");
  auto dets = open_file(dets_name, "wb");
  auto obs = open_file(obs_name, "wb");
  auto errors = open_file(err, "wb");
  sampler_.sample_write(shots, dets.f, type, obs.f, obs_type, errors.f, err_type, replay_file.f, replay_type);
  finish(dets);
  finish(obs);
  finish(errors);
}

std::unique_ptr<MeasurementsToDetectionEventsConverterHandle> circuit_compile_m2d_converter(
    const CircuitHandle &handle, bool skip) {
  return std::make_unique<MeasurementsToDetectionEventsConverterHandle>(reference(handle.get(), skip), handle.get());
}

MeasurementsToDetectionEventsConverterHandle::MeasurementsToDetectionEventsConverterHandle(
    Bits ref, const stim::Circuit &circuit)
    : reference_(std::move(ref)), stats_(checked_stats(circuit)), circuit_(circuit.without_noise()) {}

std::uint64_t MeasurementsToDetectionEventsConverterHandle::num_measurements() const {
  return stats_.num_measurements;
}

std::uint64_t MeasurementsToDetectionEventsConverterHandle::num_detectors() const {
  return stats_.num_detectors;
}

std::uint64_t MeasurementsToDetectionEventsConverterHandle::num_observables() const {
  return stats_.num_observables;
}

std::uint64_t MeasurementsToDetectionEventsConverterHandle::num_sweep_bits() const {
  return stats_.num_sweep_bits;
}

DetectorSampleBatch MeasurementsToDetectionEventsConverterHandle::convert_packed(
    Input measurements, Input sweeps, bool has_sweeps, std::uint64_t shots, ObservableMode mode) const {
  check_batch(shots, stats_);
  size_t d = num_detectors();
  size_t o = mode == ObservableMode::Omit ? 0 : num_observables();
  check_shape(shots, d + o);
  check_input(measurements, shots, num_measurements());
  check_input(sweeps, shots, has_sweeps ? num_sweep_bits() : 0);
  if (!shots) return {};
  Table output(d + o, shots);
  {
    auto m = to_columns(measurements, shots, num_measurements());
    auto s = to_columns(sweeps, shots, has_sweeps ? num_sweep_bits() : 0);
    stim::measurements_to_detection_events_helper(m, s, output, circuit_, stats_, reference_, o != 0);
  }
  if (mode == ObservableMode::Prepend) {
    return {packed(shots, {{output, o, d}, {output, d, 0}}), {}};
  }
  const bool separate = mode == ObservableMode::Separate || mode == ObservableMode::Only ||
                        mode == ObservableMode::SeparateAndAppend;
  return {
      mode == ObservableMode::Only ? Bytes{} : packed_columns(output, shots, mode == ObservableMode::Separate ? d : d + o),
      separate ? packed(shots, {{output, o, d}}) : Bytes{},
  };
}

void MeasurementsToDetectionEventsConverterHandle::convert_file(
    rust::Str measurements_path, rust::Str measurements_format,
    rust::Str sweep_path, rust::Str sweep_format,
    rust::Str dets_path, rust::Str dets_format,
    bool append, rust::Str obs_path, rust::Str obs_format) const {
  auto input_name = path(measurements_path);
  auto sweep_name = path(sweep_path, true);
  auto dets_name = path(dets_path);
  auto obs_name = path(obs_path, true);
  auto input_type = format(measurements_format);
  auto sweep_type = format(sweep_format);
  auto output_type = format(dets_format);
  auto obs_type = format(obs_format);
  if (output_type == Format::SAMPLE_FORMAT_PTB64 || (!obs_name.empty() && obs_type == Format::SAMPLE_FORMAT_PTB64)) {
    throw std::invalid_argument("File conversion cannot write ptb64 records");
  }
  auto check_width = [](uint64_t width, Format type) {
    if (!width && (type == Format::SAMPLE_FORMAT_B8 || type == Format::SAMPLE_FORMAT_R8 ||
                   type == Format::SAMPLE_FORMAT_PTB64)) {
      throw std::invalid_argument("File conversion requires non-empty binary input records");
    }
  };
  check_width(num_measurements(), input_type);
  if (!sweep_name.empty()) check_width(num_sweep_bits(), sweep_type);
  check_batch(1024, stats_);
  check_shape(1024, num_detectors() + (append || !obs_name.empty() ? num_observables() : 0));
  distinct_paths({input_name, sweep_name, dets_name, obs_name});
  auto in = open_file(input_name, "rb");
  auto sweeps = open_file(sweep_name, "rb");
  auto out = open_file(dets_name, "wb");
  auto obs = open_file(obs_name, "wb");
  stim::stream_measurements_to_detection_events_helper<W>(
      in.f, input_type, sweeps.f, sweep_type, out.f, output_type, circuit_, stats_, append, reference_, obs.f, obs_type);
  if (std::ferror(in.f) || (sweeps.f && std::ferror(sweeps.f))) {
    throw std::runtime_error("Failed to read measurements or sweep bits");
  }
  finish(out);
  finish(obs);
}
}  // namespace stimrs::bridge
