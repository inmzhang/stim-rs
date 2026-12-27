#include "stim-cxx/include/stim_rs_bridge.h"

#include <algorithm>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "stim/diagram/base64.h"
#include "stim/diagram/crumble.h"
#include "stim/diagram/detector_slice/detector_slice_set.h"
#include "stim/diagram/gltf.h"
#include "stim/diagram/graph/match_graph_3d_drawer.h"
#include "stim/diagram/graph/match_graph_svg_drawer.h"
#include "stim/diagram/timeline/timeline_3d_drawer.h"
#include "stim/diagram/timeline/timeline_ascii_drawer.h"
#include "stim/diagram/timeline/timeline_svg_drawer.h"
#include "stim/simulators/error_analyzer.h"

namespace stimrs::bridge {
namespace {
using stim_draw_internal::CoordFilter;
using Mode = stim_draw_internal::DiagramTimelineSvgDrawerMode;

rust::String svg_output(std::string_view svg, bool html) {
  if (!html) return rust::String(svg.data(), svg.size());
  // Only the base64 payload is dynamic, so the iframe markup can be escaped once.
  std::ostringstream out;
  out << R"HTML(<iframe style="width: 100%; height: 300px; overflow: hidden; resize: both; border: 1px dashed gray;" frameBorder="0" srcdoc=")HTML"
      << R"HTML(&lt;img style=&quot;max-width: 100%; max-height: 100%&quot; src=&quot;data:image/svg+xml;base64,)HTML";
  stim_draw_internal::write_data_as_base64_to(svg, out);
  out << R"HTML(&quot;/&gt;"></iframe>)HTML";
  return rust::String(out.str());
}

rust::String gltf_output(std::string_view gltf, bool html) {
  if (!html) return rust::String(gltf.data(), gltf.size());
  std::ostringstream out;
  stim_draw_internal::write_html_viewer_for_gltf_data(gltf, out);
  return rust::String(out.str());
}

void check_feedback_targets(const stim::Circuit &circuit) {
  // The timeline drawers assume a feedback pair has a qubit for its second endpoint.
  for (const auto &op : circuit.operations) {
    if (op.gate_type == stim::GateType::REPEAT) {
      check_feedback_targets(op.repeat_block_body(circuit));
    } else if (stim::GATE_DATA[op.gate_type].flags & stim::GATE_CAN_TARGET_BITS) {
      for (size_t k = 1; k < op.targets.size(); k += 2) {
        if (op.targets[k - 1].is_classical_bit_target() && op.targets[k].is_classical_bit_target()) {
          throw std::invalid_argument("Cannot draw a feedback pair with two classical targets");
        }
      }
    }
  }
}

std::vector<CoordFilter> parse_filters(const stim::Circuit &circuit, rust::Slice<const rust::String> entries) {
  if (entries.empty()) return {CoordFilter{}};
  std::vector<CoordFilter> result;
  result.reserve(entries.size());
  bool all_observables = false;
  for (const auto &entry : entries) {
    std::string_view value(entry.data(), entry.size());
    if (value == "L") {
      all_observables = true;
    } else {
      result.push_back(CoordFilter::parse_from(value));
    }
  }
  if (all_observables) {
    // A circuit can name one observable with a very large index.
    std::set<stim::DemTarget> observables;
    collect_observables(circuit, observables);
    for (auto obs : observables) {
      result.push_back(CoordFilter{{}, true, obs});
    }
  }
  return result;
}

enum class DiagramKind {
  TimelineText, TimelineSvg, Timeline3d, DetectorText, DetectorSvg, TimeSlice, TimeDetectorSlice,
  MatchGraphSvg, MatchGraph3d, Interactive,
};

struct Diagram {
  DiagramKind kind;
  bool html;
};

Diagram parse_diagram(rust::Str name) {
  using K = DiagramKind;
  std::string_view type(name.data(), name.size());
  bool html = type.ends_with("-html");
  if (html) type.remove_suffix(5);
  if (type == "interactive") return {K::Interactive, html};
  if (type == "timeline-text" && !html) return {K::TimelineText, false};
  if (type == "timeline-svg" || type == "timeline") return {K::TimelineSvg, html};
  if (type == "timeline-3d") return {K::Timeline3d, html};
  if (!html && (type == "detslice-text" || type == "detector-slice-text")) return {K::DetectorText, false};
  if (type == "detslice-svg" || type == "detslice" || type == "detector-slice-svg" || type == "detector-slice") {
    return {K::DetectorSvg, html};
  }
  if (type == "time-slice-svg" || type == "timeslice-svg" || type == "timeslice" || type == "time-slice") {
    return {K::TimeSlice, html};
  }
  if (type == "detslice-with-ops" || type == "detslice-with-ops-svg" || type == "time+detector-slice-svg") {
    return {K::TimeDetectorSlice, html};
  }
  if (type == "matchgraph-svg" || type == "match-graph-svg" ||
      (html && (type == "matchgraph" || type == "match-graph"))) return {K::MatchGraphSvg, html};
  if (type == "matchgraph-3d" || type == "match-graph-3d") return {K::MatchGraph3d, html};
  throw std::invalid_argument("Unrecognized diagram type: " + std::string(name));
}

rust::String draw_graph(const stim::DetectorErrorModel &model, DiagramKind kind, bool html) {
  if (kind != DiagramKind::MatchGraphSvg && kind != DiagramKind::MatchGraph3d) {
    throw std::invalid_argument("Expected a matching graph diagram");
  }
  check_dem_sizes(model);
  std::ostringstream out;
  if (kind == DiagramKind::MatchGraphSvg) {
    stim_draw_internal::dem_match_graph_to_svg_diagram_write_to(model, out);
    return svg_output(out.str(), html);
  }
  stim_draw_internal::dem_match_graph_to_basic_3d_diagram(model).to_gltf_scene().to_json().write(out);
  return gltf_output(out.str(), html);
}
}  // namespace

rust::String detector_error_model_diagram(const DetectorErrorModelHandle &handle, rust::Str type_name) {
  auto [kind, html] = parse_diagram(type_name);
  return draw_graph(handle.get(), kind, html);
}

rust::String circuit_diagram(
    const CircuitHandle &handle, rust::Str type_name, bool has_tick_range, std::uint64_t start,
    std::uint64_t count, std::size_t rows, rust::Slice<const rust::String> filter_coords) {
  using K = DiagramKind;
  auto [kind, html] = parse_diagram(type_name);
  const auto &circuit = handle.get();
  if (has_tick_range && (!count || count > UINT64_MAX - start)) {
    throw std::invalid_argument("Tick range must be non-empty and must not overflow");
  }
  auto filters = parse_filters(circuit, filter_coords);
  std::ostringstream out;
  if (kind == K::Interactive) {
    // Crumble can also edit fragments that refer to a preceding measurement record.
    stim_draw_internal::write_crumble_html_with_preloaded_circuit(circuit, out);
    return rust::String(out.str());
  }
  check_record_lookbacks(circuit);
  if (kind == K::TimelineText || kind == K::TimelineSvg || kind == K::Timeline3d) check_feedback_targets(circuit);
  if ((kind == K::TimelineText || kind == K::TimelineSvg) && !circuit.count_qubits() &&
      (circuit.count_detectors() || circuit.count_observables() || !circuit.blocks.empty())) {
    throw std::invalid_argument("Timeline annotations require at least one qubit");
  }
  if (kind == K::TimelineText) {
    if (has_tick_range) throw std::invalid_argument("timeline-text does not support a tick range");
    out << stim_draw_internal::DiagramTimelineAsciiDrawer::make_diagram(circuit);
    return rust::String(out.str());
  }
  if (kind == K::Timeline3d) {
    stim_draw_internal::DiagramTimeline3DDrawer::circuit_to_basic_3d_diagram(circuit)
        .to_gltf_scene().to_json().write(out);
    return gltf_output(out.str(), html);
  }
  if (kind == K::MatchGraphSvg || kind == K::MatchGraph3d) {
    stim::DetectorErrorModel dem;
    try {
      dem = stim::ErrorAnalyzer::circuit_to_detector_error_model(circuit, true, true, false, 1, false, false);
    } catch (const std::invalid_argument &) {
      dem = stim::ErrorAnalyzer::circuit_to_detector_error_model(circuit, false, true, false, 1, false, false);
    }
    return draw_graph(dem, kind, html);
  }

  const auto ticks = circuit.count_ticks();
  if (ticks >= UINT64_MAX - 1) throw std::invalid_argument("Too many ticks for a diagram");
  if (kind == K::TimelineSvg) {
    // Stim allows a timeline beyond the last tick, with empty qubit lines.
    start = std::min(start, ticks + 1);
    stim_draw_internal::DiagramTimelineSvgDrawer::make_diagram_write_to(
        circuit, out, start, count, Mode::SVG_MODE_TIMELINE, filters);
    return svg_output(out.str(), html);
  }
  if (start > ticks) throw std::invalid_argument("Slice starts past the last tick");
  count = std::min(count, ticks + 1 - start);
  if (count > SIZE_MAX / 2) throw std::invalid_argument("Slice grid size overflow");
  if (kind == K::DetectorText || kind == K::DetectorSvg) {
    auto slices = stim_draw_internal::DetectorSliceSet::from_circuit_ticks(circuit, start, count, filters);
    if (kind == K::DetectorText) {
      slices.write_text_diagram_to(out);
      return rust::String(out.str());
    }
    slices.write_svg_diagram_to(out, std::min<uint64_t>(rows, count));
    return svg_output(out.str(), html);
  }

  Mode mode = kind == K::TimeSlice ? Mode::SVG_MODE_TIME_SLICE : Mode::SVG_MODE_TIME_DETECTOR_SLICE;
  // A trailing TICK has no following time slice. Stim divides by the grid width.
  if (!circuit.operations.empty() && circuit.operations.back().gate_type == stim::GateType::TICK) {
    count = std::min(count, ticks - start);
  }
  if (!count || count > std::numeric_limits<int>::max()) {
    throw std::invalid_argument("Time slice count outside the renderer's range");
  }
  check_feedback_targets(circuit);
  stim_draw_internal::DiagramTimelineSvgDrawer::make_diagram_write_to(
      circuit, out, start, count, mode, filters, std::min<uint64_t>(rows, count));
  return svg_output(out.str(), html);
}

}  // namespace stimrs::bridge
