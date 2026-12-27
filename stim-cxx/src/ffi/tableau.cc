#include "stim-cxx/include/stim_rs_bridge.h"
#include "stim-cxx/src/lib.rs.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "stim/util_bot/probability_util.h"
#include "stim/util_top/circuit_vs_tableau.h"
#include "stim/util_top/stabilizers_to_tableau.h"
#include "stim/util_top/stabilizers_vs_amplitudes.h"

namespace stimrs::bridge {

PackedTableau tableau_to_packed(const TableauHandle &handle) {
  const auto &t = handle.get();
  const auto n = t.num_qubits;
  check_shape(n, n);
  return PackedTableau{
      n,
      packed_rows(t.xs.xt, n, n),
      packed_rows(t.xs.zt, n, n),
      packed_rows(t.zs.xt, n, n),
      packed_rows(t.zs.zt, n, n),
      packed_bits(t.xs.signs, n),
      packed_bits(t.zs.signs, n),
  };
}

static bool preserves_commutation(const stim::Tableau<W> &t) {
  if (t.num_qubits < W / 4) return t.satisfies_invariants();
  // Test each generator against all X (then all Z) generators in parallel.
  stim::simd_bits<W> anti(t.num_qubits);
  for (const auto *half : {&t.xs, &t.zs}) {
    const auto xs = half->xt.transposed();
    const auto zs = half->zt.transposed();
    for (size_t q = 0; q < t.num_qubits; ++q) {
      for (const auto *other : {&t.xs, &t.zs}) {
        auto g = (*other)[q];
        // Only X_q and Z_q should anticommute. A valid row leaves the accumulator zero.
        anti[q] = half != other;
        g.xs.for_each_set_bit([&](size_t i) { anti ^= zs[i]; });
        g.zs.for_each_set_bit([&](size_t i) { anti ^= xs[i]; });
        if (anti.not_zero()) return false;
      }
    }
  }
  return true;
}

std::unique_ptr<TableauHandle> tableau_from_packed(
    rust::Slice<const std::uint8_t> x2x,
    rust::Slice<const std::uint8_t> x2z,
    rust::Slice<const std::uint8_t> z2x,
    rust::Slice<const std::uint8_t> z2z,
    rust::Slice<const std::uint8_t> x_signs,
    rust::Slice<const std::uint8_t> z_signs,
    std::size_t n) {
  check_shape(n, n);
  const auto stride = (n + 7) / 8;
  for (const auto &quadrant : {x2x, x2z, z2x, z2z}) {
    if (quadrant.size() != n * stride) {
      throw std::invalid_argument("Invalid packed tableau quadrant length");
    }
  }
  if (x_signs.size() != stride || z_signs.size() != stride) {
    throw std::invalid_argument("Invalid packed tableau sign vector length");
  }
  stim::Tableau<W> t(n);
  for (std::size_t row = 0; row < n; ++row) {
    copy_row(t.xs.xt[row].u8, x2x.data() + row * stride, n);
    copy_row(t.xs.zt[row].u8, x2z.data() + row * stride, n);
    copy_row(t.zs.xt[row].u8, z2x.data() + row * stride, n);
    copy_row(t.zs.zt[row].u8, z2z.data() + row * stride, n);
  }
  copy_row(t.xs.signs.u8, x_signs.data(), n);
  copy_row(t.zs.signs.u8, z_signs.data(), n);
  if (!preserves_commutation(t)) {
    throw std::invalid_argument(
        "The given tableau data don't describe a valid Clifford operation. "
        "All generator outputs must commute except X_k and Z_k for the same k.");
  }
  return std::make_unique<TableauHandle>(std::move(t));
}

std::unique_ptr<TableauHandle> new_tableau(std::size_t num_qubits) {
  check_shape(num_qubits, num_qubits);
  return std::make_unique<TableauHandle>(num_qubits);
}

std::unique_ptr<TableauHandle> tableau_random(std::size_t num_qubits) {
  check_shape(num_qubits, num_qubits);
  auto rng = stim::externally_seeded_rng();
  return std::make_unique<TableauHandle>(
      stim::Tableau<W>::random(num_qubits, rng));
}

std::unique_ptr<TableauIteratorHandle> tableau_iter_all(
    std::size_t num_qubits,
    bool unsigned_only) {
  // Stim 1.16's CommutingPauliStringIterator computes the limit as signed int (1 << n).
  if (num_qubits >= std::numeric_limits<int>::digits) {
    throw std::invalid_argument("Too many qubits for tableau iteration");
  }
  return std::make_unique<TableauIteratorHandle>(num_qubits, !unsigned_only);
}

std::unique_ptr<TableauIteratorHandle> tableau_iterator_clone(const TableauIteratorHandle &handle) {
  return std::make_unique<TableauIteratorHandle>(handle.get());
}

std::unique_ptr<TableauHandle> tableau_iterator_next(TableauIteratorHandle &handle) {
  if (!handle.get().iter_next()) {
    return nullptr;
  }
  return std::make_unique<TableauHandle>(handle.get().result);
}

std::unique_ptr<TableauHandle> tableau_from_named_gate(rust::Str name) {
  const auto &gate = stim::GATE_DATA.at(std::string_view(name.data(), name.size()));
  if (!(gate.flags & stim::GATE_IS_UNITARY)) {
    throw std::out_of_range("Recognized name, but not unitary: " + std::string(name));
  }
  return std::make_unique<TableauHandle>(gate.tableau<W>());
}

static bool parse_endian(rust::Str endian) {
  std::string_view name(endian.data(), endian.size());
  if (name == "little") return true;
  if (name == "big") return false;
  throw std::invalid_argument("endian not in ['little', 'big']");
}

std::unique_ptr<TableauHandle> tableau_from_state_vector_data(
    rust::Slice<const float> state_vector,
    rust::Str endian) {
  auto little_endian = parse_endian(endian);
  if (state_vector.size() % 2 != 0) {
    throw std::invalid_argument("state_vector must contain an even number of floats");
  }
  std::vector<std::complex<float>> amplitudes;
  amplitudes.reserve(state_vector.size() / 2);
  for (size_t k = 0; k < state_vector.size(); k += 2) {
    if (!std::isfinite(state_vector[k]) || !std::isfinite(state_vector[k + 1])) {
      throw std::invalid_argument("Non-finite state vector amplitude");
    }
    amplitudes.emplace_back(state_vector[k], state_vector[k + 1]);
  }
  auto circuit = stim::stabilizer_state_vector_to_circuit(amplitudes, little_endian);
  return std::make_unique<TableauHandle>(
      stim::circuit_to_tableau<W>(circuit, false, false, false));
}

std::unique_ptr<TableauHandle> tableau_from_unitary_matrix_data(
    rust::Slice<const float> matrix,
    rust::Str endian) {
  auto little_endian = parse_endian(endian);
  if (matrix.size() % 2 != 0) {
    throw std::invalid_argument("matrix must contain an even number of floats");
  }
  size_t num_complex = matrix.size() / 2;
  size_t n = (size_t)std::sqrt((double)num_complex);
  if (n * n != num_complex) {
    throw std::invalid_argument("matrix must be square");
  }
  std::vector<std::vector<std::complex<float>>> converted(n, std::vector<std::complex<float>>(n));
  for (size_t row = 0; row < n; row++) {
    for (size_t col = 0; col < n; col++) {
      size_t k = (row * n + col) * 2;
      if (!std::isfinite(matrix[k]) || !std::isfinite(matrix[k + 1])) {
        throw std::invalid_argument("Non-finite unitary matrix entry");
      }
      converted[row][col] = std::complex<float>(matrix[k], matrix[k + 1]);
    }
  }
  return std::make_unique<TableauHandle>(
      stim::unitary_to_tableau<W>(converted, little_endian));
}

std::unique_ptr<TableauHandle> tableau_from_conjugated_generator_texts(
    rust::Slice<const rust::String> xs,
    rust::Slice<const rust::String> zs) {
  size_t n = xs.size();
  if (n != zs.size()) {
    throw std::invalid_argument("len(xs) != len(zs)");
  }
  check_shape(n, n);

  stim::Tableau<W> result(n);
  auto assign = [n](auto &half, auto texts, const char *length_error) {
    for (size_t q = 0; q < n; ++q) {
      const auto &text = texts[q];
      stim::PauliString<W> p(std::string_view(text.data(), text.size()));
      if (p.num_qubits != n) throw std::invalid_argument(length_error);
      half[q] = p;
    }
  };
  assign(result.xs, xs, "not all(len(p) == len(xs) for p in xs)");
  assign(result.zs, zs, "not all(len(p) == len(zs) for p in zs)");
  if (!preserves_commutation(result)) {
    throw std::invalid_argument(
        "The given generator outputs don't describe a valid Clifford operation.\n"
        "They don't preserve commutativity.\n"
        "Everything must commute, except for X_k anticommuting with Z_k for each k.");
  }
  return std::make_unique<TableauHandle>(std::move(result));
}

std::unique_ptr<TableauHandle> tableau_from_stabilizer_texts(
    rust::Slice<const rust::String> stabilizers,
    bool allow_redundant,
    bool allow_underconstrained) {
  std::vector<stim::PauliString<W>> parsed;
  parsed.reserve(stabilizers.size());
  for (const auto &text : stabilizers) {
    parsed.emplace_back(std::string_view(text.data(), text.size()));
    check_shape(parsed.back().num_qubits, parsed.back().num_qubits);
  }
  return std::make_unique<TableauHandle>(stim::stabilizers_to_tableau<W>(
      parsed, allow_redundant, allow_underconstrained, false));
}

std::unique_ptr<TableauHandle> tableau_then(
    const TableauHandle &handle,
    const TableauHandle &second) {
  if (handle.get().num_qubits != second.get().num_qubits) {
    throw std::invalid_argument("len(self) != len(second)");
  }
  return std::make_unique<TableauHandle>(handle.get().then(second.get()));
}

std::unique_ptr<TableauHandle> tableau_clone(const TableauHandle &handle) {
  return std::make_unique<TableauHandle>(handle.get());
}

bool tableau_equals(const TableauHandle &left, const TableauHandle &right) {
  return left.get() == right.get();
}

void check_tableau_growth(uint64_t n) {
  // Stim reserves 10% extra space in Tableau::expand.
  auto padded = stim::add_saturate(n, n / 10 + 1);
  check_shape(padded, padded);
}

std::unique_ptr<TableauHandle> tableau_add(
    const TableauHandle &left,
    const TableauHandle &right) {
  check_tableau_growth(stim::add_saturate(left.get().num_qubits, right.get().num_qubits));
  return std::make_unique<TableauHandle>(left.get() + right.get());
}

void tableau_add_assign(TableauHandle &left, const TableauHandle &right) {
  check_tableau_growth(stim::add_saturate(left.get().num_qubits, right.get().num_qubits));
  left.get() += right.get();
}

std::vector<size_t> validated_tableau_targets(
    size_t num_qubits,
    const stim::Tableau<W> &gate,
    rust::Slice<const std::size_t> targets) {
  if (targets.size() != gate.num_qubits) {
    throw std::invalid_argument("len(targets) != len(gate)");
  }
  std::vector<size_t> out;
  out.reserve(targets.size());
  std::vector<bool> used(targets.size() <= 16 ? 0 : num_qubits);
  for (size_t k : targets) {
    if (k >= num_qubits) {
      throw std::invalid_argument("target >= len(tableau)");
    }
    if (used.empty() ? std::find(out.begin(), out.end(), k) != out.end() : used[k]) {
      throw std::invalid_argument("target collision on qubit " + std::to_string(k));
    }
    if (!used.empty()) used[k] = true;
    out.push_back(k);
  }
  return out;
}

void tableau_append(
    TableauHandle &handle,
    const TableauHandle &gate,
    rust::Slice<const std::size_t> targets) {
  handle.get().inplace_scatter_append(
      gate.get(), validated_tableau_targets(handle.get().num_qubits, gate.get(), targets));
}

void tableau_prepend(
    TableauHandle &handle,
    const TableauHandle &gate,
    rust::Slice<const std::size_t> targets) {
  handle.get().inplace_scatter_prepend(
      gate.get(), validated_tableau_targets(handle.get().num_qubits, gate.get(), targets));
}

std::unique_ptr<TableauHandle> tableau_inverse(const TableauHandle &handle, bool unsigned_only) {
  return std::make_unique<TableauHandle>(handle.get().inverse(unsigned_only));
}

std::unique_ptr<TableauHandle> tableau_raised_to(const TableauHandle &handle, std::int64_t exponent) {
  // Stim negates negative exponents, which would overflow for INT64_MIN.
  if (exponent == INT64_MIN) {
    auto half = handle.get().raised_to(exponent / 2);
    return std::make_unique<TableauHandle>(half.then(half));
  }
  return std::make_unique<TableauHandle>(handle.get().raised_to(exponent));
}

static void check_tableau_target(const TableauHandle &handle, std::size_t target) {
  if (target >= handle.get().num_qubits) {
    throw std::invalid_argument("not 0 <= target < len(tableau)");
  }
}

int tableau_sign(const TableauHandle &handle, PauliAxis axis, size_t target) {
  check_tableau_target(handle, target);
  const auto &t = handle.get();
  switch (axis) {
    case PauliAxis::X: return t.xs.signs[target] ? -1 : 1;
    case PauliAxis::Y: return t.eval_y_obs(target).sign ? -1 : 1;
    case PauliAxis::Z: return t.zs.signs[target] ? -1 : 1;
  }
  throw std::invalid_argument("Invalid Pauli axis");
}

uint8_t tableau_output_pauli(
    const TableauHandle &handle, PauliAxis axis, size_t input, size_t output, bool inverse) {
  const auto &t = handle.get();
  switch (axis) {
    case PauliAxis::X:
      return inverse ? t.inverse_x_output_pauli_xyz(input, output) : t.x_output_pauli_xyz(input, output);
    case PauliAxis::Y:
      return inverse ? t.inverse_y_output_pauli_xyz(input, output) : t.y_output_pauli_xyz(input, output);
    case PauliAxis::Z:
      return inverse ? t.inverse_z_output_pauli_xyz(input, output) : t.z_output_pauli_xyz(input, output);
  }
  throw std::invalid_argument("Invalid Pauli axis");
}

std::unique_ptr<PauliStringHandle> tableau_output(
    const TableauHandle &handle, PauliAxis axis, size_t target, bool inverse, bool unsigned_only) {
  check_tableau_target(handle, target);
  const auto &t = handle.get();
  switch (axis) {
    case PauliAxis::X:
      if (inverse) return std::make_unique<PauliStringHandle>(t.inverse_x_output(target, unsigned_only));
      return std::make_unique<PauliStringHandle>(t.xs[target]);
    case PauliAxis::Y:
      return std::make_unique<PauliStringHandle>(
          inverse ? t.inverse_y_output(target, unsigned_only) : t.eval_y_obs(target));
    case PauliAxis::Z:
      if (inverse) return std::make_unique<PauliStringHandle>(t.inverse_z_output(target, unsigned_only));
      return std::make_unique<PauliStringHandle>(t.zs[target]);
  }
  throw std::invalid_argument("Invalid Pauli axis");
}

std::unique_ptr<PauliStringHandle> tableau_conjugate_pauli_string(
    const TableauHandle &handle,
    const PauliStringHandle &pauli_string) {
  return std::make_unique<PauliStringHandle>(handle.get()(pauli_string.get().ref()));
}

std::unique_ptr<PauliStringHandle> tableau_conjugate_pauli_string_within(
    const TableauHandle &handle,
    const PauliStringHandle &pauli_string,
    rust::Slice<const std::size_t> targets,
    bool inverse) {
  auto result = pauli_string.get();
  result.ref().do_tableau(
      handle.get(), {targets.data(), targets.data() + targets.size()}, inverse);
  return std::make_unique<PauliStringHandle>(std::move(result));
}

rust::Vec<OwnedPauliString> owned_paulis(std::vector<stim::PauliString<W>> paulis) {
  rust::Vec<OwnedPauliString> result;
  result.reserve(paulis.size());
  for (auto &p : paulis) result.push_back({std::make_unique<PauliStringHandle>(std::move(p))});
  return result;
}

rust::Vec<OwnedPauliString> tableau_to_stabilizers(const TableauHandle &handle, bool canonicalize) {
  return owned_paulis(handle.get().stabilizers(canonicalize));
}

std::unique_ptr<CircuitHandle> tableau_to_circuit(
    const TableauHandle &handle,
    rust::Str method) {
  return std::make_unique<CircuitHandle>(
      stim::tableau_to_circuit(handle.get(), std::string_view(method.data(), method.size())));
}

std::unique_ptr<PauliStringHandle> tableau_to_pauli_string(const TableauHandle &handle) {
  return std::make_unique<PauliStringHandle>(handle.get().to_pauli_string());
}

std::size_t tableau_num_qubits(const TableauHandle &handle) {
  return handle.get().num_qubits;
}

rust::String tableau_to_string(const TableauHandle &handle) {
  return rust::String(handle.get().str());
}

rust::String tableau_to_repr(const TableauHandle &handle) {
  std::stringstream result;
  result << "stim.Tableau.from_conjugated_generators(\n    xs=[\n";
  for (size_t q = 0; q < handle.get().num_qubits; q++) {
    result << "        stim.PauliString(\"" << handle.get().xs[q].str() << "\"),\n";
  }
  result << "    ],\n    zs=[\n";
  for (size_t q = 0; q < handle.get().num_qubits; q++) {
    result << "        stim.PauliString(\"" << handle.get().zs[q].str() << "\"),\n";
  }
  result << "    ],\n)";
  return rust::String(result.str());
}

static rust::Vec<float> complex_to_floats(const std::vector<std::complex<float>> &values) {
  rust::Vec<float> result;
  result.reserve(values.size() * 2);
  for (auto value : values) {
    result.push_back(value.real());
    result.push_back(value.imag());
  }
  return result;
}

rust::Vec<float> tableau_to_unitary_matrix_data(const TableauHandle &handle, rust::Str endian) {
  if (handle.get().num_qubits > 15) throw std::invalid_argument("Too many qubits for a dense unitary matrix");
  return complex_to_floats(handle.get().to_flat_unitary_matrix(parse_endian(endian)));
}

static void check_state_size(size_t qubits) {
  if (qubits > 30) throw std::invalid_argument("Too many qubits for a dense state vector");
}

rust::Vec<float> state_vector_data(const stim::TableauSimulator<W> &sim, rust::Str endian) {
  check_state_size(sim.inv_state.num_qubits);
  return complex_to_floats(sim.to_state_vector(parse_endian(endian)));
}

rust::Vec<float> tableau_to_state_vector_data(const TableauHandle &handle, rust::Str endian) {
  check_state_size(handle.get().num_qubits);
  stim::TableauSimulator<W> sim(std::mt19937_64{0}, 0);
  sim.inv_state = handle.get().inverse(false);
  return state_vector_data(sim, endian);
}

}  // namespace stimrs::bridge
