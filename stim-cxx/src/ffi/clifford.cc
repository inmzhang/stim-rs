#include "stim-cxx/include/stim_rs_bridge.h"
#include "stim-cxx/src/lib.rs.h"

#include <cctype>
#include <stdexcept>

#include "stim/util_bot/probability_util.h"

namespace stimrs::bridge {

std::string_view trim_ascii(std::string_view text) {
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front()))) {
    text.remove_prefix(1);
  }
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) {
    text.remove_suffix(1);
  }
  return text;
}

std::unique_ptr<CliffordStringHandle> new_clifford_string(std::size_t num_qubits) {
  check_shape(1, num_qubits);
  return std::make_unique<CliffordStringHandle>(
      stim::CliffordString<W>(num_qubits));
}

std::unique_ptr<CliffordStringHandle> clifford_string_from_text(rust::Str text) {
  std::string_view view(text.data(), text.size());
  view = trim_ascii(view);
  if (view.empty()) {
    return std::make_unique<CliffordStringHandle>(
        stim::CliffordString<W>(0));
  }
  if (view.ends_with(',')) {
    view.remove_suffix(1);
  }

  size_t n = 1;
  for (char ch : view) {
    n += ch == ',';
  }
  stim::CliffordString<W> result(n);
  size_t start = 0;
  size_t out_index = 0;
  for (size_t end = 0; end <= view.size(); end++) {
    if (end == view.size() || view[end] == ',') {
      std::string_view segment = trim_ascii(view.substr(start, end - start));
      result.set_gate_at(out_index, stim::GATE_DATA.at(segment).id);
      start = end + 1;
      out_index += 1;
    }
  }
  return std::make_unique<CliffordStringHandle>(std::move(result));
}

std::unique_ptr<CliffordStringHandle> clifford_string_from_pauli_string(
    const PauliStringHandle &handle) {
  auto p = handle.get().ref();
  stim::CliffordString<W> result(p.num_qubits);
  result.z_signs = p.xs;
  result.x_signs = p.zs;
  return std::make_unique<CliffordStringHandle>(std::move(result));
}

std::unique_ptr<CliffordStringHandle> clifford_string_from_circuit(const CircuitHandle &handle) {
  check_expansion(handle.get());
  return std::make_unique<CliffordStringHandle>(
      stim::CliffordString<W>::from_circuit(handle.get()));
}

std::unique_ptr<CliffordStringHandle> clifford_string_random(std::size_t num_qubits) {
  check_shape(1, num_qubits);
  auto rng = stim::externally_seeded_rng();
  return std::make_unique<CliffordStringHandle>(
      stim::CliffordString<W>::random(num_qubits, rng));
}

std::unique_ptr<CliffordStringHandle> clifford_string_all_cliffords_string() {
  stim::CliffordString<W> result(24);
  result.set_gate_at(0, stim::GateType::I);
  result.set_gate_at(4, stim::GateType::H_XY);
  result.set_gate_at(8, stim::GateType::H);
  result.set_gate_at(12, stim::GateType::H_YZ);
  result.set_gate_at(16, stim::GateType::C_XYZ);
  result.set_gate_at(20, stim::GateType::C_ZYX);
  for (size_t q = 0; q < 24; q++) {
    if (q % 4) {
      result.set_gate_at(q, result.gate_at(q - 1));
    }
  }

  stim::CliffordString<W> ixyz(24);
  for (size_t q = 0; q < 24; q += 4) {
    ixyz.set_gate_at(q + 0, stim::GateType::I);
    ixyz.set_gate_at(q + 1, stim::GateType::X);
    ixyz.set_gate_at(q + 2, stim::GateType::Y);
    ixyz.set_gate_at(q + 3, stim::GateType::Z);
  }
  result *= ixyz;
  return std::make_unique<CliffordStringHandle>(std::move(result));
}

std::unique_ptr<CliffordStringHandle> clifford_string_clone(const CliffordStringHandle &handle) {
  return std::make_unique<CliffordStringHandle>(handle.get());
}

bool clifford_string_equals(const CliffordStringHandle &left, const CliffordStringHandle &right) {
  return left.get() == right.get();
}

std::size_t clifford_string_num_qubits(const CliffordStringHandle &handle) {
  return handle.get().num_qubits;
}

rust::String clifford_string_get_item_name(const CliffordStringHandle &handle, std::int64_t index) {
  auto normalized = normalize_index_or_throw(index, handle.get().num_qubits);
  auto name = stim::GATE_DATA[handle.get().gate_at(normalized)].name;
  return rust::String(name.data(), name.size());
}

void clifford_string_set_item(CliffordStringHandle &handle, std::int64_t index, rust::Str gate) {
  auto normalized = normalize_index_or_throw(index, handle.get().num_qubits);
  handle.get().set_gate_at(normalized, stim::GATE_DATA.at(trim_ascii({gate.data(), gate.size()})).id);
}

std::unique_ptr<CliffordStringHandle> clifford_string_get_slice(
    const CliffordStringHandle &handle,
    std::int64_t start,
    std::int64_t step,
    std::int64_t slice_length) {
  return std::make_unique<CliffordStringHandle>(
      handle.get().py_get_slice(start, step, slice_length));
}

std::unique_ptr<CliffordStringHandle> clifford_string_add(
    const CliffordStringHandle &left,
    const CliffordStringHandle &right) {
  return std::make_unique<CliffordStringHandle>(left.get() + right.get());
}

void clifford_string_add_assign(CliffordStringHandle &left, const CliffordStringHandle &right) {
  left.get() += right.get();
}

std::unique_ptr<CliffordStringHandle> clifford_string_mul(
    const CliffordStringHandle &left,
    const CliffordStringHandle &right) {
  return std::make_unique<CliffordStringHandle>(left.get() * right.get());
}

void clifford_string_mul_assign(CliffordStringHandle &left, const CliffordStringHandle &right) {
  left.get() *= right.get();
}

static size_t checked_clifford_repetitions(const CliffordStringHandle &handle, uint64_t repetitions) {
  if (repetitions > SIZE_MAX) throw std::invalid_argument("repetitions overflowed size_t");
  check_shape(1, stim::mul_saturate(handle.get().num_qubits, repetitions));
  return static_cast<size_t>(repetitions);
}

std::unique_ptr<CliffordStringHandle> clifford_string_repeat(
    const CliffordStringHandle &handle, std::uint64_t repetitions) {
  return std::make_unique<CliffordStringHandle>(handle.get() * checked_clifford_repetitions(handle, repetitions));
}

void clifford_string_repeat_assign(CliffordStringHandle &handle, std::uint64_t repetitions) {
  handle.get() *= checked_clifford_repetitions(handle, repetitions);
}

std::unique_ptr<CliffordStringHandle> clifford_string_pow(
    const CliffordStringHandle &handle,
    std::int64_t exponent) {
  auto copy = handle.get();
  copy.ipow(exponent);
  return std::make_unique<CliffordStringHandle>(std::move(copy));
}

void clifford_string_ipow(CliffordStringHandle &handle, std::int64_t exponent) {
  handle.get().ipow(exponent);
}

CliffordAxisOutputs clifford_string_axis_outputs(const CliffordStringHandle &handle, PauliAxis axis) {
  const auto &c = handle.get();
  switch (axis) {
    case PauliAxis::X:
      return {std::make_unique<PauliStringHandle>(c.x_outputs()), packed_bits(c.x_signs, c.num_qubits)};
    case PauliAxis::Y: {
      stim::simd_bits<W> signs(c.num_qubits);
      auto y = c.y_outputs_and_signs(signs);
      return {std::make_unique<PauliStringHandle>(std::move(y)), packed_bits(signs, c.num_qubits)};
    }
    case PauliAxis::Z:
      return {std::make_unique<PauliStringHandle>(c.z_outputs()), packed_bits(c.z_signs, c.num_qubits)};
  }
  throw std::invalid_argument("Invalid Pauli axis");
}

rust::String clifford_string_to_string(const CliffordStringHandle &handle) {
  return rust::String(handle.get().py_str());
}

rust::String clifford_string_to_repr(const CliffordStringHandle &handle) {
  return rust::String(handle.get().py_repr());
}

}  // namespace stimrs::bridge
