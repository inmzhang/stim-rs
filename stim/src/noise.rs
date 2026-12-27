use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::sync::Arc;

use crate::{Circuit, CircuitInstruction, CircuitItem, Gate, GateTarget, Result, StimError};

#[derive(Clone, Debug)]
struct NoiseOperation {
    gate: Gate,
    args: Vec<f64>,
}

// Preserve lexicographic gate order and group identical probabilities bit-for-bit.
impl Ord for NoiseOperation {
    fn cmp(&self, other: &Self) -> Ordering {
        self.gate.name().cmp(other.gate.name()).then_with(|| {
            self.args
                .iter()
                .map(|x| x.to_bits())
                .cmp(other.args.iter().map(|x| x.to_bits()))
        })
    }
}

impl PartialOrd for NoiseOperation {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for NoiseOperation {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for NoiseOperation {}

impl NoiseOperation {
    fn new(gate_name: &str, args: &[f64]) -> Result<Self> {
        let gate = Gate::new(gate_name)?;
        if gate.produces_measurements() || !gate.is_noisy_gate() {
            return Err(StimError::new(format!(
                "'{}' is not a pure noise channel",
                gate.name()
            )));
        }
        validate_gate_args(gate.name(), args, &gate.num_parens_arguments_range())?;
        Ok(Self {
            gate,
            args: args.to_vec(),
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
struct NoiseRule {
    after: Vec<NoiseOperation>,
    flip_result: f64,
}

impl NoiseRule {
    #[must_use]
    fn new() -> Self {
        Self::default()
    }

    fn with_after(mut self, gate_name: &str, args: &[f64]) -> Result<Self> {
        let operation = NoiseOperation::new(gate_name, args)?;
        if args.iter().any(|&p| p > 0.0) {
            self.after.push(operation);
        }
        Ok(self)
    }

    fn with_flip_result(mut self, probability: f64) -> Result<Self> {
        validate_probability(probability, "flip_result")?;
        self.flip_result = probability;
        Ok(self)
    }

    fn resolve(&self, source: RuleSource) -> ResolvedNoiseRule<'_> {
        ResolvedNoiseRule {
            after: &self.after,
            flip_result: self.flip_result,
            source,
        }
    }
}

/// Applies a noise model to a circuit and returns a noisy circuit.
///
/// The built-in models expand repeat blocks and apply coordinate shifts using
/// [`Circuit::flattened`]. They treat `TICK` as a time boundary, including tagged
/// ticks. Reusing a qubit in a tick is an error except for single-qubit
/// Clifford gates and classical feedback. Measurement gates that already
/// have a probability argument cannot receive additional result flips.
///
/// Both presets add measurement noise to `MPP` products with basis `X`, `Y`,
/// `Z`, `XX`, `YY` or `ZZ`. Mixed-basis products and products of three or
/// more Paulis pass through unchanged and still count as measurements for
/// timing. Heralded noise channels record flags and leave their targets active.
pub trait NoiseModel {
    /// Produces a noisy circuit derived from `circuit` according to the model.
    fn noisy_circuit(&self, circuit: &Circuit) -> Result<Circuit>;

    /// Adds noise to the circuit except for leading and trailing MPP/annotation boundaries.
    fn noisy_circuit_skipping_mpp_boundaries(&self, circuit: &Circuit) -> Result<Circuit> {
        // Resolve shifts across both boundaries before the middle is transformed.
        let circuit = circuit.try_flattened()?;
        let gate_at = |index| match circuit.top_level_item(index) {
            CircuitItem::Instruction(instruction) => instruction.gate(),
            CircuitItem::RepeatBlock(_) => unreachable!("flattening expands all repeat blocks"),
        };
        let boundary = |gate| {
            matches!(
                gate,
                Gate::TICK
                    | Gate::OBSERVABLE_INCLUDE
                    | Gate::DETECTOR
                    | Gate::MPP
                    | Gate::QUBIT_COORDS
                    | Gate::SHIFT_COORDS
            )
        };
        let mut start = 0;
        let mut end = circuit.len();
        while start < circuit.len() && boundary(gate_at(start)) {
            start += 1;
        }
        while end > 0 && boundary(gate_at(end - 1)) {
            end -= 1;
        }
        while end < circuit.len() && gate_at(end) != Gate::MPP {
            end += 1;
        }
        while end > 0 && gate_at(end - 1) == Gate::TICK {
            end -= 1;
        }
        if end <= start {
            return Err(StimError::new("end <= start"));
        }

        Ok(circuit.slice(None, Some(start as isize), 1)?
            + self.noisy_circuit(&circuit.slice(Some(start as isize), Some(end as isize), 1)?)?
            + circuit.slice(Some(end as isize), None, 1)?)
    }
}

#[derive(Clone, Copy, Debug)]
struct NoiseStrength {
    single_qubit_depolarization: f64,
    two_qubit_depolarization: f64,
    measurement_depolarization: f64,
    measurement_flip: f64,
    reset_z_bias_flip: f64,
    reset_x_bias_flip: f64,
    reset_y_bias_flip: f64,
    idle_depolarization: f64,
    additional_depolarization_waiting_for_measure_or_reset: f64,
}

impl NoiseStrength {
    fn uniform_depolarizing(probability: f64) -> Result<Self> {
        validate_probability(probability, "uniform_depolarizing probability")?;
        Ok(Self {
            single_qubit_depolarization: probability,
            two_qubit_depolarization: probability,
            measurement_depolarization: probability,
            measurement_flip: probability,
            reset_z_bias_flip: probability,
            reset_x_bias_flip: probability,
            reset_y_bias_flip: probability,
            idle_depolarization: probability,
            additional_depolarization_waiting_for_measure_or_reset: 0.0,
        })
    }

    fn si1000(probability: f64) -> Result<Self> {
        let measurement_flip = probability * 5.0;
        validate_probability(measurement_flip, "SI1000 measurement flip probability (5p)")?;
        Ok(Self {
            single_qubit_depolarization: probability / 10.0,
            two_qubit_depolarization: probability,
            measurement_depolarization: probability,
            measurement_flip,
            reset_z_bias_flip: probability * 2.0,
            reset_x_bias_flip: 0.0,
            reset_y_bias_flip: 0.0,
            idle_depolarization: probability / 10.0,
            additional_depolarization_waiting_for_measure_or_reset: probability * 2.0,
        })
    }
}

/// Internal pure-Rust circuit noise model layered on top of `stim::Circuit`.
#[derive(Clone, Debug, Default)]
struct NoiseModelConfig {
    idle_depolarization: f64,
    additional_depolarization_waiting_for_measure_or_reset: f64,
    gate_rules: BTreeMap<Gate, NoiseRule>,
    measure_rules: BTreeMap<&'static str, NoiseRule>,
    any_clifford_1q_rule: Option<NoiseRule>,
    any_clifford_2q_rule: Option<NoiseRule>,
}

impl NoiseModelConfig {
    #[must_use]
    fn new() -> Self {
        Self::default()
    }

    fn with_idle_depolarization(mut self, probability: f64) -> Result<Self> {
        validate_probability(probability, "idle_depolarization")?;
        self.idle_depolarization = probability;
        Ok(self)
    }

    fn with_additional_depolarization_waiting_for_measure_or_reset(
        mut self,
        probability: f64,
    ) -> Result<Self> {
        validate_probability(
            probability,
            "additional_depolarization_waiting_for_measure_or_reset",
        )?;
        self.additional_depolarization_waiting_for_measure_or_reset = probability;
        Ok(self)
    }

    fn with_gate_rule(mut self, gate_name: &str, rule: NoiseRule) -> Result<Self> {
        let gate = Gate::new(gate_name)?;
        self.gate_rules.insert(gate, rule);
        Ok(self)
    }

    #[must_use]
    fn with_measure_rule(mut self, basis: &'static str, rule: NoiseRule) -> Self {
        self.measure_rules.insert(basis, rule);
        self
    }

    #[must_use]
    fn with_any_clifford_1q_rule(mut self, rule: NoiseRule) -> Self {
        self.any_clifford_1q_rule = Some(rule);
        self
    }

    #[must_use]
    fn with_any_clifford_2q_rule(mut self, rule: NoiseRule) -> Self {
        self.any_clifford_2q_rule = Some(rule);
        self
    }

    fn from_strength(strength: NoiseStrength) -> Result<Self> {
        let two_qubit_channel = "DEPOLARIZE2";
        let measurement_rule = NoiseRule::new()
            .with_after("DEPOLARIZE1", &[strength.measurement_depolarization])?
            .with_flip_result(strength.measurement_flip)?;
        let two_qubit_measurement_rule = NoiseRule::new()
            .with_after(two_qubit_channel, &[strength.measurement_depolarization])?
            .with_flip_result(strength.measurement_flip)?;

        let mut config = Self::new()
            .with_idle_depolarization(strength.idle_depolarization)?
            .with_additional_depolarization_waiting_for_measure_or_reset(
                strength.additional_depolarization_waiting_for_measure_or_reset,
            )?
            .with_any_clifford_1q_rule(
                NoiseRule::new()
                    .with_after("DEPOLARIZE1", &[strength.single_qubit_depolarization])?,
            )
            .with_any_clifford_2q_rule(
                NoiseRule::new()
                    .with_after(two_qubit_channel, &[strength.two_qubit_depolarization])?,
            )
            .with_measure_rule("X", measurement_rule.clone())
            .with_measure_rule("Y", measurement_rule.clone())
            .with_measure_rule("Z", measurement_rule)
            .with_measure_rule("XX", two_qubit_measurement_rule.clone())
            .with_measure_rule("YY", two_qubit_measurement_rule.clone())
            .with_measure_rule("ZZ", two_qubit_measurement_rule);

        if strength.reset_z_bias_flip > 0.0 {
            config = config.with_gate_rule(
                "R",
                NoiseRule::new().with_after("X_ERROR", &[strength.reset_z_bias_flip])?,
            )?;
        }

        if strength.reset_x_bias_flip > 0.0 {
            config = config.with_gate_rule(
                "RX",
                NoiseRule::new().with_after("Z_ERROR", &[strength.reset_x_bias_flip])?,
            )?;
        }

        if strength.reset_y_bias_flip > 0.0 {
            config = config.with_gate_rule(
                "RY",
                NoiseRule::new().with_after("X_ERROR", &[strength.reset_y_bias_flip])?,
            )?;
        }

        Ok(config)
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum TickUse {
    #[default]
    Idle,
    Feedback,
    SingleQubitClifford,
    Exclusive,
}

#[derive(Default)]
struct QubitState {
    usage: TickUse,
    active: bool,
    measured_or_reset: bool,
    single_noise_applied: bool,
}

impl NoiseModel for NoiseModelConfig {
    fn noisy_circuit(&self, circuit: &Circuit) -> Result<Circuit> {
        let mut output = Circuit::new();
        let flattened = circuit.try_flattened()?;
        let mut after = BTreeMap::new();
        let mut qubit_targets = Vec::new();
        // Keep one sparse, sorted entry per live qubit, even for large qubit IDs.
        let mut qubits = BTreeMap::<u32, QubitState>::new();
        let mut any_measure_or_reset = false;

        for index in 0..flattened.len() {
            let CircuitItem::Instruction(instruction) = flattened.top_level_item(index) else {
                unreachable!("flattening expands all repeat blocks");
            };

            if instruction.gate() == Gate::TICK {
                append_grouped_noise_ops(&mut output, &mut after)?;
                self.append_tick_noise(&mut output, &mut qubits, any_measure_or_reset)?;
                any_measure_or_reset = false;
                output.append_instruction(&instruction)?;
                continue;
            }

            if is_annotation(instruction.gate()) {
                output.append_instruction(&instruction)?;
                continue;
            }

            for instruction in split_instruction_for_noise(&instruction)?.iter() {
                let gate = instruction.gate();
                let usage = if occurs_in_classical_control_system(instruction) {
                    TickUse::Feedback
                } else if gate.is_unitary() && gate.is_single_qubit_gate() {
                    TickUse::SingleQubitClifford
                } else {
                    TickUse::Exclusive
                };
                let rule = if usage == TickUse::Feedback {
                    None
                } else {
                    self.resolve_noise_rule(instruction)
                };
                let once_per_tick = rule
                    .as_ref()
                    .is_some_and(|r| r.source == RuleSource::AnyClifford1Q);
                let measured = measures_qubits(instruction);
                let reset = gate.is_reset();
                qubit_targets.clear();
                for qubit in instruction.targets().iter().filter_map(|t| t.qubit_value()) {
                    let state = qubits.entry(qubit).or_default();
                    state.usage = match (state.usage, usage) {
                        (TickUse::Idle | TickUse::Feedback, next) => next,
                        (prev, TickUse::Feedback) => prev,
                        (TickUse::SingleQubitClifford, TickUse::SingleQubitClifford) => usage,
                        _ => {
                            return Err(StimError::new(format!(
                                "qubit reused in the same TICK: {instruction}"
                            )));
                        }
                    };
                    state.active = !measured || reset;
                    state.measured_or_reset |= measured || reset;
                    any_measure_or_reset |= measured || reset;
                    if !once_per_tick || !state.single_noise_applied {
                        qubit_targets.push(qubit);
                        state.single_noise_applied |= once_per_tick;
                    }
                }
                let Some(rule) = rule else {
                    output.append_instruction(instruction)?;
                    continue;
                };
                if rule.flip_result > 0.0 {
                    if !instruction.gate_args().is_empty() {
                        return Err(StimError::new(format!(
                            "cannot inject result flips into already-parameterized instruction '{instruction}'"
                        )));
                    }
                    output.append_gate_targets_with_tag(
                        gate,
                        instruction.targets(),
                        &[rule.flip_result],
                        instruction.tag(),
                    )?;
                } else {
                    output.append_instruction(instruction)?;
                }
                record_noise_operations(&mut after, &qubit_targets, rule.after);
            }
        }

        append_grouped_noise_ops(&mut output, &mut after)?;
        Ok(output)
    }
}

/// A near-uniform depolarizing noise model.
///
/// The supplied probability sets the one- and two-qubit depolarization,
/// idle depolarization, measurement noise and reset error rates.
///
/// ```
/// use stim::{Circuit, noise::UniformDepolarizing};
///
/// let circuit: Circuit = "H 0\nTICK\nM 0".parse()?;
/// let noisy = circuit.with_noise(UniformDepolarizing::new(0.001)?)?;
/// assert_eq!(noisy.num_measurements(), 1);
/// assert!(noisy.to_string().contains("M(0.001) 0"));
/// # Ok::<(), stim::StimError>(())
/// ```
#[derive(Clone, Debug)]
pub struct UniformDepolarizing {
    config: Arc<NoiseModelConfig>,
}

impl UniformDepolarizing {
    /// Creates the standard near-uniform depolarizing noise model.
    pub fn new(probability: f64) -> Result<Self> {
        Ok(Self {
            config: Arc::new(NoiseModelConfig::from_strength(
                NoiseStrength::uniform_depolarizing(probability)?,
            )?),
        })
    }
}

impl NoiseModel for UniformDepolarizing {
    fn noisy_circuit(&self, circuit: &Circuit) -> Result<Circuit> {
        self.config.noisy_circuit(circuit)
    }
}

/// A superconducting-inspired SI1000 noise model.
///
/// For base probability `p`, the model uses `p / 10` for single-qubit gates
/// and idle noise, `p` for two-qubit gates and measurement depolarization,
/// `2p` for Z-basis reset errors and `5p` for result flips. At each `TICK`
/// containing a measurement or reset, all other active qubits receive an
/// additional `2p` depolarization. This stacks with ordinary idle noise.
/// See [the SI1000 timing rules](https://arxiv.org/pdf/2108.10457#page=4)
/// and [`NoiseModel`] for the measurement bases supported by this preset.
#[derive(Clone, Debug)]
pub struct Si1000 {
    config: Arc<NoiseModelConfig>,
}

impl Si1000 {
    /// Creates the superconducting-inspired SI1000 noise model.
    ///
    /// Returns an error unless `probability` is finite and in `0.0..=0.2`,
    /// so that the result flip probability `5p` is at most one.
    pub fn new(probability: f64) -> Result<Self> {
        Ok(Self {
            config: Arc::new(NoiseModelConfig::from_strength(NoiseStrength::si1000(
                probability,
            )?)?),
        })
    }
}

impl NoiseModel for Si1000 {
    fn noisy_circuit(&self, circuit: &Circuit) -> Result<Circuit> {
        self.config.noisy_circuit(circuit)
    }
}

struct ResolvedNoiseRule<'a> {
    after: &'a [NoiseOperation],
    flip_result: f64,
    source: RuleSource,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RuleSource {
    ExplicitGate,
    ExplicitMeasure,
    AnyClifford1Q,
    AnyClifford2Q,
    CombinedMeasureReset,
}

impl NoiseModelConfig {
    fn append_tick_noise(
        &self,
        output: &mut Circuit,
        qubits: &mut BTreeMap<u32, QubitState>,
        any_measure_or_reset: bool,
    ) -> Result<()> {
        let extra = self.additional_depolarization_waiting_for_measure_or_reset;
        let mut idle = Vec::new();
        let mut waiting = Vec::new();
        qubits.retain(|&qubit, state| {
            if !state.active {
                return false;
            }
            if self.idle_depolarization > 0.0 && state.usage == TickUse::Idle {
                idle.push(qubit);
            }
            if any_measure_or_reset && extra > 0.0 && !state.measured_or_reset {
                waiting.push(qubit);
            }
            *state = QubitState {
                active: true,
                ..Default::default()
            };
            true
        });
        if !idle.is_empty() {
            output.append(Gate::DEPOLARIZE1, &idle, &[self.idle_depolarization])?;
        }
        if !waiting.is_empty() {
            output.append(Gate::DEPOLARIZE1, &waiting, &[extra])?;
        }
        Ok(())
    }

    fn resolve_noise_rule(
        &self,
        instruction: &CircuitInstruction,
    ) -> Option<ResolvedNoiseRule<'_>> {
        let gate = instruction.gate();
        if let Some(rule) = self.gate_rules.get(&gate) {
            return Some(rule.resolve(RuleSource::ExplicitGate));
        }
        if gate.is_unitary() {
            if gate.is_single_qubit_gate() {
                return self
                    .any_clifford_1q_rule
                    .as_ref()
                    .map(|r| r.resolve(RuleSource::AnyClifford1Q));
            }
            if gate.is_two_qubit_gate() {
                return self
                    .any_clifford_2q_rule
                    .as_ref()
                    .map(|r| r.resolve(RuleSource::AnyClifford2Q));
            }
        }
        if !measures_qubits(instruction) {
            return None;
        }

        let measure = measurement_basis_for_instruction(instruction)
            .and_then(|basis| self.measure_rules.get(basis.as_ref()))
            .map(|r| r.resolve(RuleSource::ExplicitMeasure));
        let reset_gate = match gate {
            Gate::MR => Gate::R,
            Gate::MRX => Gate::RX,
            Gate::MRY => Gate::RY,
            _ => return measure,
        };
        let after = self
            .gate_rules
            .get(&reset_gate)
            .map_or(&[][..], |rule| &rule.after);
        let flip_result = measure.as_ref().map_or(0.0, |rule| rule.flip_result);
        if after.is_empty() && flip_result == 0.0 {
            return measure;
        }
        Some(ResolvedNoiseRule {
            after,
            flip_result,
            source: RuleSource::CombinedMeasureReset,
        })
    }
}

fn validate_probability(probability: f64, context: &str) -> Result<()> {
    if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
        return Err(StimError::new(format!(
            "{context} must be a finite probability between 0 and 1, got {probability}"
        )));
    }
    Ok(())
}

fn validate_gate_args(gate_name: &str, args: &[f64], allowed_counts: &[u8]) -> Result<()> {
    if !allowed_counts
        .iter()
        .any(|&count| usize::from(count) == args.len())
    {
        return Err(StimError::new(format!(
            "wrong number of arguments for '{gate_name}': got {}, expected one of {:?}",
            args.len(),
            allowed_counts
        )));
    }

    if args.len() == 1 {
        validate_probability(args[0], gate_name)?;
    } else if !args.is_empty() {
        let mut total = 0.0;
        for probability in args {
            validate_probability(*probability, gate_name)?;
            total += probability;
        }
        if total > 1.0 + f64::EPSILON {
            return Err(StimError::new(format!(
                "noise-channel probabilities for '{gate_name}' must sum to at most 1, got {total}"
            )));
        }
    }

    Ok(())
}

fn measures_qubits(instruction: &CircuitInstruction) -> bool {
    instruction.num_measurements() > 0
        && !matches!(
            instruction.gate(),
            Gate::MPAD | Gate::HERALDED_ERASE | Gate::HERALDED_PAULI_CHANNEL_1
        )
}

fn is_annotation(gate: Gate) -> bool {
    matches!(
        gate,
        Gate::DETECTOR
            | Gate::OBSERVABLE_INCLUDE
            | Gate::QUBIT_COORDS
            | Gate::SHIFT_COORDS
            | Gate::MPAD
    )
}

fn occurs_in_classical_control_system(instruction: &CircuitInstruction) -> bool {
    let gate = instruction.gate();
    if is_annotation(gate) || gate == Gate::TICK {
        return true;
    }

    gate.is_unitary()
        && gate.is_two_qubit_gate()
        && instruction
            .targets()
            .as_chunks::<2>()
            .0
            .iter()
            .all(|pair| pair.iter().any(|t| t.is_classical_bit_target()))
}

fn split_instruction_for_noise(
    instruction: &CircuitInstruction,
) -> Result<Cow<'_, [CircuitInstruction]>> {
    let gate = instruction.gate();
    let targets = instruction.targets();
    let split = |group: &[GateTarget]| {
        CircuitInstruction::new(
            gate,
            group.iter().copied(),
            instruction.gate_args().iter().copied(),
            instruction.tag(),
        )
    };

    if gate == Gate::MPP && instruction.num_measurements() > 1 {
        return targets
            .chunk_by(|a, b| a.is_combiner() || b.is_combiner())
            .map(split)
            .collect::<Result<Vec<_>>>()
            .map(Cow::Owned);
    }

    // Stim can fuse classical feedback and ordinary two-qubit gates into one instruction.
    if gate.is_two_qubit_gate()
        && targets.len() > 2
        && targets.iter().any(|t| t.is_classical_bit_target())
        && !occurs_in_classical_control_system(instruction)
    {
        return targets
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| split(pair))
            .collect::<Result<Vec<_>>>()
            .map(Cow::Owned);
    }
    Ok(Cow::Borrowed(std::slice::from_ref(instruction)))
}

fn measurement_basis_for_instruction(
    instruction: &CircuitInstruction,
) -> Option<Cow<'static, str>> {
    let basis = match instruction.gate() {
        Gate::M | Gate::MR => "Z",
        Gate::MX | Gate::MRX => "X",
        Gate::MY | Gate::MRY => "Y",
        Gate::MXX => "XX",
        Gate::MYY => "YY",
        Gate::MZZ => "ZZ",
        Gate::MPP => {
            let basis = instruction
                .targets()
                .iter()
                .filter(|t| !t.is_combiner())
                .map(|t| t.pauli_type())
                .collect();
            return Some(Cow::Owned(basis));
        }
        _ => return None,
    };
    Some(Cow::Borrowed(basis))
}

fn record_noise_operations<'a>(
    grouped_operations: &mut BTreeMap<&'a NoiseOperation, Vec<u32>>,
    qubit_targets: &[u32],
    operations: &'a [NoiseOperation],
) {
    if qubit_targets.is_empty() {
        return;
    }

    for operation in operations {
        grouped_operations
            .entry(operation)
            .or_default()
            .extend_from_slice(qubit_targets);
    }
}

fn append_grouped_noise_ops(
    output: &mut Circuit,
    grouped_operations: &mut BTreeMap<&NoiseOperation, Vec<u32>>,
) -> Result<()> {
    for (operation, targets) in grouped_operations {
        if targets.is_empty() {
            continue;
        }
        output.append(operation.gate, targets, &operation.args)?;
        targets.clear();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        NoiseModel, NoiseModelConfig, NoiseOperation, NoiseRule, RuleSource, Si1000,
        UniformDepolarizing, append_grouped_noise_ops, is_annotation,
        measurement_basis_for_instruction, occurs_in_classical_control_system,
        record_noise_operations, split_instruction_for_noise, validate_gate_args,
        validate_probability,
    };
    use crate::Circuit;

    #[test]
    fn uniform_depolarizing_adds_gate_and_measurement_noise() {
        let circuit: Circuit = "H 0\nTICK\nM 0".parse().unwrap();

        let noisy = UniformDepolarizing::new(0.001)
            .unwrap()
            .noisy_circuit(&circuit)
            .unwrap();

        assert_eq!(
            noisy.to_string(),
            "H 0\nDEPOLARIZE1(0.001) 0\nTICK\nM(0.001) 0\nDEPOLARIZE1(0.001) 0"
        );
    }

    #[test]
    fn tagged_ticks_flush_noise_and_preserve_tags_and_precise_coordinates() {
        let circuit: Circuit = r"H[prep\C\B] 0
TICK[first]
M[read out\n] !0
DETECTOR[check](0.1234567890123456) rec[-1]"
            .parse()
            .unwrap();
        let noisy = circuit
            .with_noise(UniformDepolarizing::new(0.125).unwrap())
            .unwrap();
        let expected: Circuit = r"H[prep\C\B] 0
DEPOLARIZE1(0.125) 0
TICK[first]
M[read out\n](0.125) !0
DETECTOR[check](0.1234567890123456) rec[-1]
DEPOLARIZE1(0.125) 0"
            .parse()
            .unwrap();
        assert_eq!(noisy, expected);
    }

    #[test]
    fn fused_feedback_and_quantum_pairs_only_depolarize_the_quantum_pair() {
        let circuit: Circuit = "M 0\nTICK\nCX[tag] rec[-1] 1 2 3 sweep[0] 4"
            .parse()
            .unwrap();
        let noisy = circuit
            .with_noise(UniformDepolarizing::new(0.125).unwrap())
            .unwrap();
        assert_eq!(
            noisy.to_string(),
            "M(0.125) 0\nDEPOLARIZE1(0.125) 0\nTICK\nCX[tag] rec[-1] 1 2 3 sweep[0] 4\nDEPOLARIZE2(0.125) 2 3"
        );
    }

    #[test]
    fn single_qubit_noise_is_applied_once_per_qubit_per_tick() {
        let circuit: Circuit = "REPEAT 2 {\nH 0 0\nS 0 1\nTICK\n}".parse().unwrap();
        let noisy = circuit
            .with_noise(UniformDepolarizing::new(0.125).unwrap())
            .unwrap();
        let round = "H 0 0\nS 0 1\nDEPOLARIZE1(0.125) 0 1\nTICK";
        assert_eq!(noisy.to_string(), format!("{round}\n{round}"));
    }

    #[test]
    fn internal_config_splits_mpp_measurement_rules_by_basis() {
        let model = NoiseModelConfig::new()
            .with_any_clifford_1q_rule(NoiseRule::new())
            .with_any_clifford_2q_rule(NoiseRule::new())
            .with_measure_rule(
                "ZZ",
                NoiseRule::new()
                    .with_after("DEPOLARIZE1", &[0.125])
                    .unwrap()
                    .with_flip_result(0.25)
                    .unwrap(),
            )
            .with_measure_rule("XX", NoiseRule::new().with_flip_result(0.375).unwrap());

        let circuit: Circuit = "MPP Z0*Z1 X2*X3 X4*X5*X6".parse().unwrap();
        let noisy = model.noisy_circuit(&circuit).unwrap();

        assert_eq!(
            noisy.to_string(),
            "MPP(0.25) Z0*Z1\nMPP(0.375) X2*X3\nMPP X4*X5*X6\nDEPOLARIZE1(0.125) 0 1"
        );
    }

    #[test]
    fn skipping_mpp_boundaries_only_noises_middle_circuit() {
        let circuit: Circuit = "\
QUBIT_COORDS(0, 0) 0
MPP Z0
TICK
H 0
TICK
MPP X0
DETECTOR rec[-1]"
            .parse()
            .unwrap();

        let noisy = UniformDepolarizing::new(0.001)
            .unwrap()
            .noisy_circuit_skipping_mpp_boundaries(&circuit)
            .unwrap();

        assert_eq!(
            noisy.to_string(),
            "QUBIT_COORDS(0, 0) 0\nMPP Z0\nTICK\nH 0\nDEPOLARIZE1(0.001) 0\nTICK\nMPP X0\nDETECTOR rec[-1]"
        );
    }

    #[test]
    fn skipping_mpp_boundaries_rejects_circuit_without_body() {
        let circuit: Circuit = "MPP Z0\nTICK\nDETECTOR rec[-1]".parse().unwrap();
        let error = UniformDepolarizing::new(0.001)
            .unwrap()
            .noisy_circuit_skipping_mpp_boundaries(&circuit)
            .unwrap_err();
        assert_eq!(error.to_string(), "end <= start");
    }

    #[test]
    fn feedback_preserves_tick_usage_and_idle_targets_stay_sorted() {
        let model = UniformDepolarizing::new(0.01).unwrap();
        let circuit = "H 1000000 2 1\nTICK\nM 1\nCX rec[-1] 2\nH 2\nTICK\nTICK"
            .parse()
            .unwrap();
        let noisy = model.noisy_circuit(&circuit).unwrap();
        assert_eq!(
            noisy.to_string(),
            "H 1000000 2 1\nDEPOLARIZE1(0.01) 1000000 2 1\nTICK\nM(0.01) 1\nCX rec[-1] 2\nH 2\nDEPOLARIZE1(0.01) 1 2 1000000\nTICK\nDEPOLARIZE1(0.01) 2 1000000\nTICK"
        );
        for text in [
            "M 0\nCX rec[-1] 0\nH 0",
            "H 0\nCX sweep[0] 0\nR 0",
            "CX 0 1 0 2",
        ] {
            assert!(
                model.noisy_circuit(&text.parse().unwrap()).is_err(),
                "{text}"
            );
        }
    }

    #[test]
    fn idle_noise_skips_qubits_that_were_only_annotated() {
        let circuit: Circuit = "\
QUBIT_COORDS(0, 0) 0
QUBIT_COORDS(1, 0) 1
H 0
TICK
TICK"
            .parse()
            .unwrap();

        let noisy = UniformDepolarizing::new(0.001)
            .unwrap()
            .noisy_circuit(&circuit)
            .unwrap();

        assert_eq!(
            noisy.to_string(),
            "QUBIT_COORDS(0, 0) 0\nQUBIT_COORDS(1, 0) 1\nH 0\nDEPOLARIZE1(0.001) 0\nTICK\nDEPOLARIZE1(0.001) 0\nTICK"
        );
        assert!(!noisy.to_string().contains("DEPOLARIZE1(0.001) 1"));
    }

    #[test]
    fn si1000_uses_asymmetric_reset_gate_and_measurement_rates() {
        let circuit: Circuit = "R 0\nTICK\nH 0\nTICK\nM 0".parse().unwrap();

        let noisy = Si1000::new(0.001).unwrap().noisy_circuit(&circuit).unwrap();

        assert_eq!(
            noisy.to_string(),
            "R 0\nX_ERROR(0.002) 0\nTICK\nH 0\nDEPOLARIZE1(0.0001) 0\nTICK\nM(0.005) 0\nDEPOLARIZE1(0.001) 0"
        );
    }

    #[test]
    fn si1000_checks_derived_result_flip_probability_at_construction() {
        for p in [0.0, 0.2] {
            Si1000::new(p)
                .unwrap()
                .noisy_circuit(&"M 0".parse().unwrap())
                .unwrap();
        }
        for p in [-0.01, 0.2_f64.next_up(), 1.0, f64::NAN, f64::INFINITY] {
            assert!(Si1000::new(p).is_err(), "accepted p={p}");
        }
    }

    #[test]
    fn si1000_resets_make_other_qubits_wait_and_remain_active_next_tick() {
        let model = Si1000::new(0.001).unwrap();
        for gate in ["R", "RX", "RY", "MR", "MRX", "MRY"] {
            let circuit = format!("H 0\nTICK\n{gate} 1\nTICK\nTICK").parse().unwrap();
            let noisy = model.noisy_circuit(&circuit).unwrap();
            assert!(
                noisy.to_string().ends_with(
                    "DEPOLARIZE1(0.0001) 0\nDEPOLARIZE1(0.002) 0\nTICK\nDEPOLARIZE1(0.0001) 0 1\nTICK"
                ),
                "{noisy}"
            );
        }
    }

    #[test]
    fn heralds_keep_qubits_active_without_triggering_waiting_noise() {
        let model = Si1000::new(0.001).unwrap();
        for channel in [
            "HERALDED_ERASE(0.125)",
            "HERALDED_PAULI_CHANNEL_1(0.125, 0, 0, 0)",
        ] {
            let circuit = format!("H 0 1\nTICK\n{channel} 0\nTICK\nTICK")
                .parse()
                .unwrap();
            let noisy = model.noisy_circuit(&circuit).unwrap();
            assert_eq!(noisy.num_measurements(), 1);
            assert!(
                noisy
                    .to_string()
                    .ends_with("DEPOLARIZE1(0.0001) 1\nTICK\nDEPOLARIZE1(0.0001) 0 1\nTICK"),
                "{noisy}"
            );
        }
    }

    #[test]
    fn presets_leave_mixed_and_higher_weight_mpp_products_unchanged() {
        let circuit: Circuit = "MPP[logical] X0*Y1 Z2*Z3*Z4".parse().unwrap();
        assert_eq!(
            circuit
                .with_noise(UniformDepolarizing::new(0.01).unwrap())
                .unwrap(),
            circuit
        );
        assert_eq!(
            circuit.with_noise(Si1000::new(0.01).unwrap()).unwrap(),
            circuit
        );
    }

    #[test]
    fn rejects_non_noise_channels_inside_noise_rules() {
        let error = NoiseRule::new().with_after("H", &[]).unwrap_err();
        assert!(error.to_string().contains("pure noise channel"));
    }

    #[test]
    fn internal_config_covers_combined_reset_and_classical_control_paths() {
        let model = NoiseModelConfig::new()
            .with_gate_rule(
                "R",
                NoiseRule::new().with_after("X_ERROR", &[0.25]).unwrap(),
            )
            .unwrap()
            .with_measure_rule("Z", NoiseRule::new().with_flip_result(0.125).unwrap());

        let mr_circuit: Circuit = "MR 0".parse().unwrap();
        let noisy = model.noisy_circuit(&mr_circuit).unwrap();
        assert!(noisy.to_string().contains("MR(0.125) 0"));
        assert!(noisy.to_string().contains("X_ERROR(0.25) 0"));

        let control_model = NoiseModelConfig::new().with_any_clifford_2q_rule(
            NoiseRule::new().with_after("DEPOLARIZE2", &[0.01]).unwrap(),
        );
        let classically_controlled: Circuit = "M 0\nCX rec[-1] 1".parse().unwrap();
        let noisy = control_model
            .noisy_circuit(&classically_controlled)
            .unwrap();
        assert_eq!(noisy.to_string(), "M 0\nCX rec[-1] 1");
        assert!(occurs_in_classical_control_system(
            &"CX rec[-1] 1".parse::<crate::CircuitInstruction>().unwrap()
        ));
    }

    #[test]
    fn internal_noise_validation_and_helper_paths_are_exercised() {
        let reuse_model = NoiseModelConfig::new().with_any_clifford_1q_rule(NoiseRule::new());
        let reused_qubit: Circuit = "H 0\nM 0".parse().unwrap();
        let error = reuse_model.noisy_circuit(&reused_qubit).unwrap_err();
        assert!(error.to_string().contains("qubit reused in the same TICK"));

        let measurement_flip_model = NoiseModelConfig::new()
            .with_measure_rule("XX", NoiseRule::new().with_flip_result(0.25).unwrap());
        let parameterized_measurement: Circuit = "MPP(0.125) X0*X1".parse().unwrap();
        let error = measurement_flip_model
            .noisy_circuit(&parameterized_measurement)
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("cannot inject result flips into already-parameterized instruction")
        );

        let mpp = "MPP X0*X1 Z2*Z3"
            .parse::<crate::CircuitInstruction>()
            .unwrap();
        let split = split_instruction_for_noise(&mpp).unwrap();
        assert_eq!(split.len(), 2);
        assert_eq!(
            split[0].target_groups(),
            vec![vec![
                crate::GateTarget::x(0, false).unwrap(),
                crate::GateTarget::x(1, false).unwrap(),
            ]]
        );
        assert_eq!(
            split[1].target_groups(),
            vec![vec![
                crate::GateTarget::z(2, false).unwrap(),
                crate::GateTarget::z(3, false).unwrap(),
            ]]
        );

        assert_eq!(
            split_instruction_for_noise(&"MPP X0*X1".parse::<crate::CircuitInstruction>().unwrap())
                .unwrap()
                .len(),
            1
        );

        assert!(is_annotation(crate::Gate::DETECTOR));
        assert!(!is_annotation(crate::Gate::H));

        let mut with_tag = Circuit::new();
        let tagged = crate::CircuitInstruction::new(crate::Gate::H, [0u32], [], "tag").unwrap();
        with_tag.append_instruction(&tagged).unwrap();
        assert_eq!(with_tag.to_string(), "H[tag] 0");

        let mut without_tag = Circuit::new();
        let plain = crate::CircuitInstruction::new(crate::Gate::H, [1u32], [], "").unwrap();
        without_tag.append_instruction(&plain).unwrap();
        assert_eq!(without_tag.to_string(), "H 1");

        let mut grouped = std::collections::BTreeMap::new();
        let ops = [NoiseOperation::new("X_ERROR", &[0.25]).unwrap()];
        record_noise_operations(&mut grouped, &[], &ops);
        assert!(grouped.is_empty());
        grouped.insert(&ops[0], Vec::new());
        let mut output = Circuit::new();
        append_grouped_noise_ops(&mut output, &mut grouped).unwrap();
        assert!(output.is_empty());

        let invalid_probability = validate_probability(f64::NAN, "noise").unwrap_err();
        assert!(
            invalid_probability
                .to_string()
                .contains("must be a finite probability")
        );
        let invalid_count = validate_gate_args("X_ERROR", &[], &[1]).unwrap_err();
        assert!(
            invalid_count
                .to_string()
                .contains("wrong number of arguments for 'X_ERROR'")
        );
        assert!(validate_gate_args("X_ERROR", &[0.0; 257], &[1]).is_err());
        let invalid_sum =
            validate_gate_args("PAULI_CHANNEL_1", &[0.5, 0.5, 0.5], &[3]).unwrap_err();
        assert!(invalid_sum.to_string().contains("must sum to at most 1"));
    }

    #[test]
    fn noise_helpers_cover_blank_lines_waiting_noise_and_resolution_edges() {
        let circuit: Circuit = "H 0\nH 1\n\nTICK\nM 0\nTICK".parse().unwrap();
        let model = NoiseModelConfig::new()
            .with_additional_depolarization_waiting_for_measure_or_reset(0.125)
            .unwrap()
            .with_any_clifford_2q_rule(
                NoiseRule::new().with_after("DEPOLARIZE2", &[0.01]).unwrap(),
            );
        let noisy = model.noisy_circuit(&circuit).unwrap();
        assert!(noisy.to_string().contains("DEPOLARIZE1(0.125) 1"));

        let resolved = model
            .resolve_noise_rule(&"CX 0 1".parse().unwrap())
            .expect("two-qubit rule should resolve");
        assert_eq!(resolved.source, RuleSource::AnyClifford2Q);

        assert!(model.resolve_noise_rule(&"R 0".parse().unwrap()).is_none());
        assert!(occurs_in_classical_control_system(
            &"DETECTOR rec[-1]".parse().unwrap()
        ));
        assert!(!occurs_in_classical_control_system(
            &"CX 0 1".parse().unwrap()
        ));
        assert_eq!(
            measurement_basis_for_instruction(&"H 0".parse().unwrap()),
            None
        );
    }
}
