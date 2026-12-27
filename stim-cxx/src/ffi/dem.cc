#include "stim-cxx/include/stim_rs_bridge.h"
#include "stim-cxx/src/lib.rs.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "stim/search/search.h"

namespace stimrs::bridge {

void check_dem_repeats(const stim::DetectorErrorModel &model) {
  if (model.blocks.empty()) return;
  for (const auto &op : model.instructions) {
    if (op.type == stim::DemInstructionType::DEM_REPEAT_BLOCK) {
      if (!op.repeat_block_rep_count()) throw std::invalid_argument("Can't repeat 0 times.");
      check_dem_repeats(op.repeat_block_body(model));
    }
  }
}

namespace {
// Stim sizes the replay buffer using unchecked arithmetic on nested repeat counts.
DemSizes dem_sizes(const stim::DetectorErrorModel &model) {
  DemSizes sizes;
  for (const auto &op : model.instructions) {
    sizes.operations = stim::add_saturate(sizes.operations, 1);
    if (op.type == stim::DemInstructionType::DEM_ERROR) {
      sizes.errors = stim::add_saturate(sizes.errors, 1);
      sizes.expected_errors += op.arg_data[0];
    } else if (op.type == stim::DemInstructionType::DEM_SHIFT_DETECTORS) {
      sizes.shift = stim::add_saturate(sizes.shift, op.target_data[0].data);
    } else if (op.type == stim::DemInstructionType::DEM_REPEAT_BLOCK) {
      auto body = dem_sizes(op.repeat_block_body(model));
      auto reps = op.repeat_block_rep_count();
      sizes.errors = stim::add_saturate(sizes.errors, stim::mul_saturate(reps, body.errors));
      sizes.expected_errors += reps * body.expected_errors;
      sizes.shift = stim::add_saturate(sizes.shift, stim::mul_saturate(reps, body.shift));
      sizes.operations = stim::add_saturate(sizes.operations, stim::mul_saturate(reps, std::max<uint64_t>(body.operations, 1)));
    }
  }
  return sizes;
}

rust::String dem_instruction_type_name(stim::DemInstructionType type) {
  using D = stim::DemInstructionType;
  switch (type) {
    case D::DEM_ERROR: return "error";
    case D::DEM_SHIFT_DETECTORS: return "shift_detectors";
    case D::DEM_DETECTOR: return "detector";
    case D::DEM_LOGICAL_OBSERVABLE: return "logical_observable";
    case D::DEM_REPEAT_BLOCK: return "repeat";
  }
  throw std::invalid_argument("Unrecognized DEM instruction type");
}

stim::DemInstructionType dem_instruction_type_from_name(rust::Str name) {
  std::string_view text(name.data(), name.size());
  if (text == "error") {
    return stim::DemInstructionType::DEM_ERROR;
  }
  if (text == "shift_detectors") {
    return stim::DemInstructionType::DEM_SHIFT_DETECTORS;
  }
  if (text == "detector") {
    return stim::DemInstructionType::DEM_DETECTOR;
  }
  if (text == "logical_observable") {
    return stim::DemInstructionType::DEM_LOGICAL_OBSERVABLE;
  }
  throw std::invalid_argument("unrecognized DEM instruction type");
}

}  // namespace

DemSizes check_dem_sizes(const stim::DetectorErrorModel &model) {
  auto sizes = dem_sizes(model);
  if (sizes.shift > stim::MAX_DET || model.count_detectors() > stim::MAX_DET + 1) {
    throw std::invalid_argument("Detector offset is out of range");
  }
  if (sizes.operations > model.instructions.max_size()) throw std::length_error("Flattened DEM is too large");
  return sizes;
}

std::unique_ptr<DetectorErrorModelHandle> new_detector_error_model() {
  return std::make_unique<DetectorErrorModelHandle>();
}

std::unique_ptr<DetectorErrorModelHandle> detector_error_model_from_dem_text(rust::Str text) {
  stim::DetectorErrorModel model;
  parse_program(model, text);
  check_dem_repeats(model);
  return std::make_unique<DetectorErrorModelHandle>(std::move(model));
}

std::unique_ptr<DetectorErrorModelHandle> detector_error_model_clone(
    const DetectorErrorModelHandle &handle) {
  return std::make_unique<DetectorErrorModelHandle>(handle.get());
}

std::unique_ptr<DetectorErrorModelHandle> detector_error_model_add(
    const DetectorErrorModelHandle &left,
    const DetectorErrorModelHandle &right) {
  return std::make_unique<DetectorErrorModelHandle>(left.get() + right.get());
}

void detector_error_model_add_assign(
    DetectorErrorModelHandle &left,
    const DetectorErrorModelHandle &right) {
  left.get() += right.get();
}

std::unique_ptr<DetectorErrorModelHandle> detector_error_model_mul(
    const DetectorErrorModelHandle &handle,
    std::uint64_t repetitions) {
  if (repetitions > SIZE_MAX) throw std::length_error("DEM repeat count exceeds size_t");
  return std::make_unique<DetectorErrorModelHandle>(handle.get() * repetitions);
}

void detector_error_model_mul_assign(
    DetectorErrorModelHandle &handle,
    std::uint64_t repetitions) {
  if (repetitions > SIZE_MAX) throw std::length_error("DEM repeat count exceeds size_t");
  handle.get() *= repetitions;
}

rust::String detector_error_model_to_dem_text(const DetectorErrorModelHandle &handle) {
  return rust::String(handle.get().str());
}

std::size_t detector_error_model_len(const DetectorErrorModelHandle &handle) {
  return handle.get().instructions.size();
}

DemTopLevelItemData detector_error_model_get_top_level_item(
    const DetectorErrorModelHandle &handle,
    std::size_t index) {
  if (index >= handle.get().instructions.size()) {
    throw std::invalid_argument("index out of range");
  }
  const auto &op = handle.get().instructions[index];

  DemTopLevelItemData result{
      .is_repeat_block = op.type == stim::DemInstructionType::DEM_REPEAT_BLOCK,
      .instruction_type = rust::String(),
      .tag = rust::String(op.tag.data(), op.tag.size()),
      .args = {},
      .targets = {},
      .repeat_count = 0,
  };

  if (result.is_repeat_block) {
    result.repeat_count = op.repeat_block_rep_count();
    return result;
  }

  result.instruction_type = dem_instruction_type_name(op.type);
  result.args = to_rust_vec(op.arg_data);
  result.targets = to_rust_vec(op.target_data, [](auto target) { return target.data; });
  return result;
}

std::unique_ptr<DetectorErrorModelHandle> detector_error_model_get_top_level_repeat_block_body(
    const DetectorErrorModelHandle &handle,
    std::size_t index) {
  if (index >= handle.get().instructions.size()) {
    throw std::invalid_argument("index out of range");
  }
  const auto &op = handle.get().instructions[index];
  if (op.type != stim::DemInstructionType::DEM_REPEAT_BLOCK) {
    throw std::invalid_argument("top-level item is not a repeat block");
  }
  return std::make_unique<DetectorErrorModelHandle>(op.repeat_block_body(handle.get()));
}

std::unique_ptr<DetectorErrorModelHandle> detector_error_model_get_slice(
    const DetectorErrorModelHandle &handle,
    std::int64_t start,
    std::int64_t step,
    std::int64_t slice_length) {
  auto result = std::make_unique<DetectorErrorModelHandle>(
      handle.get().py_get_slice(start, step, slice_length));
  // The upstream slice borrows non-repeat tags from the source.
  for (auto &inst : result->get().instructions) {
    if (inst.type != stim::DemInstructionType::DEM_REPEAT_BLOCK && !inst.tag.empty()) {
      inst.tag = result->get().tag_buf.take_copy(inst.tag);
    }
  }
  return result;
}

void detector_error_model_append_instruction(
    DetectorErrorModelHandle &handle,
    rust::Str instruction_type,
    rust::Slice<const double> args,
    rust::Slice<const std::uint64_t> targets,
    rust::Str tag) {
  if (std::any_of(args.begin(), args.end(), [](double v) { return !std::isfinite(v); })) {
    throw std::invalid_argument("Non-finite DEM argument");
  }
  std::vector<stim::DemTarget> owned_targets;
  owned_targets.reserve(targets.size());
  auto type = dem_instruction_type_from_name(instruction_type);
  for (auto raw : targets) {
    auto target = stim::DemTarget{raw};
    if (type == stim::DemInstructionType::DEM_SHIFT_DETECTORS) {
      if (raw > stim::MAX_DET) throw std::invalid_argument("Detector offset is out of range");
    } else if (!target.is_separator() && target.raw_id() > (target.is_observable_id() ? stim::MAX_OBS : stim::MAX_DET)) {
      throw std::invalid_argument("DEM target index is out of range");
    }
    owned_targets.push_back(target);
  }
  handle.get().append_dem_instruction(stim::DemInstruction{
      {args.data(), args.data() + args.size()},
      owned_targets,
      std::string_view(tag.data(), tag.size()),
      type,
  });
}

void detector_error_model_append_repeat_block(
    DetectorErrorModelHandle &handle,
    std::uint64_t repeat_count,
    const DetectorErrorModelHandle &body, rust::Str tag) {
  if (!repeat_count) throw std::invalid_argument("Can't repeat 0 times.");
  handle.get().append_repeat_block(repeat_count, body.get(), {tag.data(), tag.size()});
}

std::uint64_t detector_error_model_num_detectors(const DetectorErrorModelHandle &handle) {
  return handle.get().count_detectors();
}

std::uint64_t detector_error_model_num_errors(const DetectorErrorModelHandle &handle) {
  return handle.get().count_errors();
}

std::uint64_t detector_error_model_num_observables(const DetectorErrorModelHandle &handle) {
  return handle.get().count_observables();
}

rust::Vec<CoordinateEntryData> detector_error_model_get_detector_coordinates(
    const DetectorErrorModelHandle &handle,
    rust::Slice<const std::uint64_t> included_detector_indices) {
  std::set<std::uint64_t> included(
      included_detector_indices.begin(),
      included_detector_indices.end());
  return coordinate_entries(handle.get().get_detector_coordinates(included));
}

void detector_error_model_clear(DetectorErrorModelHandle &handle) {
  handle.get().clear();
}

bool detector_error_model_equals(
    const DetectorErrorModelHandle &left,
    const DetectorErrorModelHandle &right) {
  return left.get() == right.get();
}

bool detector_error_model_approx_equals(
    const DetectorErrorModelHandle &left,
    const DetectorErrorModelHandle &right,
    double atol) {
  return left.get().approx_equals(right.get(), atol);
}

std::unique_ptr<DetectorErrorModelHandle> detector_error_model_without_tags(
    const DetectorErrorModelHandle &handle) {
  return std::make_unique<DetectorErrorModelHandle>(handle.get().without_tags());
}

std::unique_ptr<DetectorErrorModelHandle> detector_error_model_flattened(
    const DetectorErrorModelHandle &handle) {
  check_dem_sizes(handle.get());
  return std::make_unique<DetectorErrorModelHandle>(handle.get().flattened());
}

std::unique_ptr<DetectorErrorModelHandle> detector_error_model_rounded(
    const DetectorErrorModelHandle &handle,
    std::uint8_t digits) {
  return std::make_unique<DetectorErrorModelHandle>(handle.get().rounded(digits));
}

std::unique_ptr<DetectorErrorModelHandle> detector_error_model_shortest_graphlike_error(
    const DetectorErrorModelHandle &handle,
    bool ignore_ungraphlike_errors) {
  check_dem_sizes(handle.get());
  return std::make_unique<DetectorErrorModelHandle>(
      stim::shortest_graphlike_undetectable_logical_error(handle.get(), ignore_ungraphlike_errors));
}

rust::String detector_error_model_shortest_error_sat_problem(
    const DetectorErrorModelHandle &handle,
    rust::Str format_name) {
  check_dem_sizes(handle.get());
  return rust::String(stim::shortest_error_sat_problem(
      handle.get(), std::string_view(format_name.data(), format_name.size())));
}

rust::String detector_error_model_likeliest_error_sat_problem(
    const DetectorErrorModelHandle &handle,
    std::int32_t quantization,
    rust::Str format_name) {
  check_dem_sizes(handle.get());
  return rust::String(stim::likeliest_error_sat_problem(
      handle.get(), quantization, std::string_view(format_name.data(), format_name.size())));
}

}  // namespace stimrs::bridge
