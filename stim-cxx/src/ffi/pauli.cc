#include "stim-cxx/include/stim_rs_bridge.h"

#include <bit>
#include <charconv>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "stim/stabilizers/flex_pauli_string.h"
#include "stim/util_bot/probability_util.h"

namespace stimrs::bridge {

void check_pauli_indices(std::string_view input) {
  // Stim allocates for the largest sparse index before checking the target range.
  const auto end = input.data() + input.size();
  for (auto p = input.data(); p != end;) {
    if (*p < '0' || *p > '9') {
      ++p;
      continue;
    }
    std::uint32_t index;
    auto [next, err] = std::from_chars(p, end, index);
    if (err != std::errc{} || index > stim::TARGET_VALUE_MASK) {
      throw std::invalid_argument("Pauli target index exceeds Stim's 24-bit limit");
    }
    p = next;
  }
}

std::unique_ptr<PauliStringHandle> pauli_string_from_flex_text(rust::Str text, bool &imag) {
  std::string_view input(text.data(), text.size());
  check_pauli_indices(input);
  auto value = stim::FlexPauliString::from_text(input);
  imag = value.imag;
  return std::make_unique<PauliStringHandle>(std::move(value.value));
}

std::unique_ptr<PauliStringHandle> pauli_string_get_slice(
    const PauliStringHandle &handle,
    std::int64_t start,
    std::int64_t step,
    std::int64_t slice_length) {
  // Rust checks the endpoints. Stim's py_get_slice narrows the index to int.
  stim::PauliString<W> result(slice_length);
  const auto &source = handle.get();
  for (std::int64_t i = 0; i < slice_length; ++i) {
    const auto index = start + i * step;
    result.xs[i] = source.xs[index];
    result.zs[i] = source.zs[index];
  }
  return std::make_unique<PauliStringHandle>(std::move(result));
}

std::unique_ptr<PauliStringHandle> pauli_string_random_with_phase(std::size_t num_qubits, bool &imag) {
  check_shape(1, num_qubits);
  auto rng = stim::externally_seeded_rng();
  imag = rng() & 1;
  return std::make_unique<PauliStringHandle>(
      stim::PauliString<W>::random(num_qubits, rng));
}

void pauli_string_set_sign(PauliStringHandle &handle, bool negative) {
  handle.get().sign = negative;
}

bool pauli_string_product_assign(
    PauliStringHandle &left,
    bool left_imag,
    const PauliStringHandle &right,
    bool right_imag,
    bool tensor) {
  if (tensor && right.get().num_qubits > PTRDIFF_MAX - left.get().num_qubits) {
    throw std::length_error("tensor product too large");
  }
  auto &lhs = left.get();
  const auto &rhs = right.get();
  // Stim's in-place multiply includes the right sign in its power of i.
  uint8_t phase = left_imag + right_imag;
  if (tensor) {
    size_t offset = lhs.num_qubits;
    lhs.ensure_num_qubits(offset + rhs.num_qubits, 1.1);
    for (size_t k = 0; k < rhs.num_qubits; ++k) {
      lhs.xs[offset + k] = rhs.xs[k];
      lhs.zs[offset + k] = rhs.zs[k];
    }
    phase += 2 * rhs.sign;
  } else {
    lhs.ensure_num_qubits(rhs.num_qubits, 1.1);
    phase += lhs.ref().inplace_right_mul_returning_log_i_scalar(rhs.ref());
  }
  if (phase & 2) lhs.sign ^= true;
  return phase & 1;
}

bool pauli_string_repeat_assign(PauliStringHandle &handle, bool imag, std::size_t power) {
  if (power && handle.get().num_qubits > PTRDIFF_MAX / power) {
    throw std::length_error("tensor power too large");
  }
  stim::FlexPauliString value(std::move(handle.get()), imag);
  value *= power;
  handle.get() = std::move(value.value);
  return value.imag;
}

rust::Slice<const std::uint8_t> pauli_string_packed_bits(const PauliStringHandle &handle, bool zs) {
  const auto &p = handle.get();
  return {(zs ? p.zs : p.xs).u8, (p.num_qubits + 7) / 8};
}

std::unique_ptr<PauliStringHandle> pauli_string_from_packed(
    rust::Slice<const std::uint8_t> xs,
    rust::Slice<const std::uint8_t> zs,
    std::size_t num_qubits,
    bool negative) {
  if (num_qubits > PTRDIFF_MAX || xs.size() != (num_qubits + 7) / 8 || zs.size() != xs.size()) {
    throw std::invalid_argument("bit-packed arrays must each have length ceil(num_qubits / 8)");
  }
  stim::PauliString<W> p(num_qubits);
  p.sign = negative;
  if (num_qubits != 0) {
    std::memcpy(p.xs.u8, xs.data(), xs.size());
    std::memcpy(p.zs.u8, zs.data(), zs.size());
    p.xs.clear_bits_past(num_qubits);
    p.zs.clear_bits_past(num_qubits);
  }
  return std::make_unique<PauliStringHandle>(std::move(p));
}

std::unique_ptr<PauliStringHandle> pauli_string_conjugate_circuit(
    const PauliStringHandle &handle,
    const CircuitHandle &circuit,
    bool inverse) {
  auto p = handle.get().ref();
  return std::make_unique<PauliStringHandle>(
      inverse ? p.before(circuit.get()) : p.after(circuit.get()));
}

std::unique_ptr<PauliStringHandle> new_pauli_string(std::size_t num_qubits) {
  check_shape(1, num_qubits);
  return std::make_unique<PauliStringHandle>(num_qubits);
}

std::unique_ptr<PauliStringHandle> pauli_string_clone(const PauliStringHandle &handle) {
  return std::make_unique<PauliStringHandle>(handle.get());
}

bool pauli_string_equals(const PauliStringHandle &left, const PauliStringHandle &right) {
  return left.get() == right.get();
}

std::size_t pauli_string_num_qubits(const PauliStringHandle &handle) {
  return handle.get().num_qubits;
}

std::size_t pauli_string_weight(const PauliStringHandle &handle) {
  return handle.get().ref().weight();
}

std::uint8_t pauli_string_get_item(const PauliStringHandle &handle, std::int64_t index) {
  return handle.get().py_get_item(index);
}

void pauli_string_set_item(PauliStringHandle &handle, std::int64_t index, std::uint8_t new_pauli) {
  auto normalized = normalize_index_or_throw(index, handle.get().num_qubits);
  if (new_pauli > 3) {
    throw std::out_of_range("Expected new_pauli in [0, 1, 2, 3]");
  }
  int z = (new_pauli >> 1) & 1;
  int x = (new_pauli & 1) ^ z;
  handle.get().xs[normalized] = x;
  handle.get().zs[normalized] = z;
}

std::unique_ptr<PauliStringHandle> pauli_string_random(std::size_t num_qubits) {
  check_shape(1, num_qubits);
  auto rng = stim::externally_seeded_rng();
  return std::make_unique<PauliStringHandle>(
      stim::PauliString<W>::random(num_qubits, rng));
}

std::unique_ptr<PauliStringIteratorHandle> pauli_string_iter_all(
    std::size_t num_qubits,
    std::size_t min_weight,
    std::size_t max_weight,
    bool allow_x,
    bool allow_y,
    bool allow_z) {
  check_shape(1, num_qubits);
  return std::make_unique<PauliStringIteratorHandle>(
      num_qubits, min_weight, max_weight, allow_x, allow_y, allow_z);
}

std::unique_ptr<PauliStringIteratorHandle> pauli_string_iterator_clone(const PauliStringIteratorHandle &handle) {
  return std::make_unique<PauliStringIteratorHandle>(handle.get());
}

std::unique_ptr<PauliStringHandle> pauli_string_iterator_next(PauliStringIteratorHandle &handle) {
  if (!handle.get().iter_next()) {
    return nullptr;
  }
  return std::make_unique<PauliStringHandle>(handle.get().result);
}

bool pauli_string_commutes(const PauliStringHandle &handle, const PauliStringHandle &other) {
  return handle.get().ref().commutes(other.get().ref());
}

rust::Vec<std::uint64_t> pauli_string_pauli_indices(
    const PauliStringHandle &handle,
    rust::Str included_paulis) {
  bool keep_i = false;
  bool keep_x = false;
  bool keep_y = false;
  bool keep_z = false;
  for (char c : std::string_view(included_paulis.data(), included_paulis.size())) {
    switch (c) {
      case 'i':
      case 'I':
      case '_':
        keep_i = true;
        break;
      case 'x':
      case 'X':
        keep_x = true;
        break;
      case 'y':
      case 'Y':
        keep_y = true;
        break;
      case 'z':
      case 'Z':
        keep_z = true;
        break;
      default:
        throw std::invalid_argument("Invalid character in include string: " + std::string(1, c));
    }
  }

  rust::Vec<std::uint64_t> result;
  size_t n64 = handle.get().xs.num_u64_padded();
  for (size_t k = 0; k < n64; k++) {
    uint64_t x = handle.get().xs.u64[k];
    uint64_t z = handle.get().zs.u64[k];
    uint64_t u = 0;
    if (keep_i) {
      u |= ~x & ~z;
    }
    if (keep_x) {
      u |= x & ~z;
    }
    if (keep_y) {
      u |= x & z;
    }
    if (keep_z) {
      u |= ~x & z;
    }
    while (u) {
      uint8_t v = std::countr_zero(u);
      uint64_t q = k * 64 + v;
      if (q >= handle.get().num_qubits) {
        return result;
      }
      result.push_back(q);
      u &= u - 1;
    }
  }
  return result;
}

int pauli_string_sign_code(const PauliStringHandle &handle) {
  return handle.get().sign ? -1 : 1;
}

std::unique_ptr<TableauHandle> pauli_string_to_tableau(const PauliStringHandle &handle) {
  auto p = handle.get().ref();
  auto result = new_tableau(p.num_qubits);
  result->get().xs.signs = p.zs;
  result->get().zs.signs = p.xs;
  return result;
}

rust::String pauli_string_to_string(const PauliStringHandle &handle) {
  return rust::String(handle.get().str());
}

}  // namespace stimrs::bridge
