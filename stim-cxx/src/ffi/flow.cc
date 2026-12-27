#include "stim-cxx/include/stim_rs_bridge.h"
#include "stim-cxx/src/lib.rs.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "stim/util_bot/probability_util.h"
#include "stim/util_top/circuit_flow_generators.h"
#include "stim/util_top/circuit_inverse_qec.h"
#include "stim/util_top/has_flow.h"

namespace stimrs::bridge {
namespace {
using Flow = stim::Flow<W>;

FlowData to_data(Flow flow) {
  return {
      rust::String(flow.str()),
      std::make_unique<PauliStringHandle>(std::move(flow.input)),
      std::make_unique<PauliStringHandle>(std::move(flow.output)),
      to_rust_vec(flow.measurements),
      to_rust_vec(flow.observables, [](uint32_t id) -> uint64_t { return id; }),
  };
}

rust::Vec<FlowData> to_data(std::vector<Flow> flows) {
  rust::Vec<FlowData> result;
  result.reserve(flows.size());
  for (auto &flow : flows) result.push_back(to_data(std::move(flow)));
  return result;
}

Flow to_native(const FlowRef &parts) {
  Flow flow{parts.input.get().ref(), parts.output.get().ref(), {parts.measurements.begin(), parts.measurements.end()}, {}};
  flow.observables.reserve(parts.observables.size());
  for (auto obs : parts.observables) {
    if (obs > UINT32_MAX) throw std::invalid_argument("Observable index exceeds 32 bits");
    flow.observables.push_back(static_cast<uint32_t>(obs));
  }
  flow.canonicalize();
  return flow;
}

std::vector<Flow> to_native(rust::Slice<const FlowRef> refs) {
  std::vector<Flow> flows;
  flows.reserve(refs.size());
  for (const auto &ref : refs) flows.push_back(to_native(ref));
  return flows;
}
}  // namespace

FlowData parse_flow(rust::Str text) {
  std::string_view input(text.data(), text.size());
  if (auto arrow = input.find("->"); arrow != std::string_view::npos) {
    check_pauli_indices(input.substr(0, arrow));
    auto start = input.find_first_not_of(' ', arrow + 2);
    if (start != std::string_view::npos) {
      auto token = input.substr(start, input.find(' ', start) - start);
      if (token.starts_with('-')) token.remove_prefix(1);
      if (token.empty()) throw std::invalid_argument("Missing flow output after sign");
      // Measurement and observable indices have their own 32-bit ranges.
      if (!token.starts_with('r') && !token.starts_with('o')) check_pauli_indices(token);
    }
  }
  return to_data(Flow::from_str(input));
}

FlowData flow_from_parts(const FlowRef &flow) {
  return to_data(to_native(flow));
}

FlowData multiply_flows(const FlowRef &lhs, const FlowRef &rhs) {
  return to_data(to_native(lhs) * to_native(rhs));
}

rust::Vec<FlowData> GateDataHandle::flows() const {
  return to_data(stim::GATE_DATA.at(type_).flows<W>());
}

bool circuit_has_flows(
    const CircuitHandle &handle, rust::Slice<const FlowRef> refs, bool unsigned_only) {
  check_record_lookbacks(handle.get());
  auto flows = to_native(refs);
  if (unsigned_only) {
    auto results = stim::check_if_circuit_has_unsigned_stabilizer_flows<W>(handle.get(), flows);
    return std::all_of(results.begin(), results.end(), [](bool b) { return b; });
  }
  auto rng = stim::externally_seeded_rng();
  auto results = stim::sample_if_circuit_has_stabilizer_flows<W>(256, rng, handle.get(), flows);
  return std::all_of(results.begin(), results.end(), [](bool b) { return b; });
}

rust::Vec<FlowData> circuit_flow_generators(const CircuitHandle &handle) {
  check_record_lookbacks(handle.get());
  return to_data(stim::circuit_flow_generators<W>(handle.get()));
}

rust::Vec<FlowSolution> circuit_solve_flow_measurements(
    const CircuitHandle &handle, rust::Slice<const FlowRef> refs) {
  check_record_lookbacks(handle.get());
  auto flows = to_native(refs);
  return to_rust_vec(stim::solve_for_flow_measurements<W>(handle.get(), flows), [](const auto &solution) {
    return FlowSolution{solution.has_value(), solution ? to_rust_vec(*solution) : rust::Vec<int32_t>{}};
  });
}

std::unique_ptr<CircuitHandle> circuit_time_reversed_for_flows(
    rust::Vec<FlowData> &out, const CircuitHandle &handle, rust::Slice<const FlowRef> refs, bool keep_measurements) {
  check_record_lookbacks(handle.get());
  auto flows = to_native(refs);
  auto [circuit, reversed] = stim::circuit_inverse_qec<W>(handle.get(), flows, keep_measurements);
  out = to_data(std::move(reversed));
  return std::make_unique<CircuitHandle>(std::move(circuit));
}
}  // namespace stimrs::bridge
