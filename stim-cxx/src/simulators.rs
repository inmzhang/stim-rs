use crate::stabilizers::owned_paulis;
use crate::{BitTableData, Circuit, FlipTableKind, PauliAxis, PauliString, Tableau, ffi};

bridge_handle!(
    TableauSimulator,
    TableauSimulatorHandle,
    tableau_simulator_clone
);

impl TableauSimulator {
    pub fn canonical_stabilizers(&self) -> Result<Vec<PauliString>, cxx::Exception> {
        ffi::tableau_simulator_canonical_stabilizers(self.inner()).map(owned_paulis)
    }

    pub fn to_state_vector_data(&self, endian: &str) -> Result<Vec<f32>, cxx::Exception> {
        ffi::tableau_simulator_to_state_vector(self.inner(), endian)
    }

    #[must_use]
    pub fn new(num_qubits: usize, seed: u64) -> Self {
        Self {
            inner: ffi::new_tableau_simulator(seed, num_qubits)
                .expect("invalid simulator or stabilizer dimensions"),
        }
    }

    #[must_use]
    pub fn num_qubits(&self) -> usize {
        ffi::tableau_simulator_num_qubits(self.inner())
    }

    pub fn set_num_qubits(&mut self, new_num_qubits: usize) {
        self.try_set_num_qubits(new_num_qubits)
            .expect("invalid simulator or stabilizer dimensions");
    }

    pub fn try_set_num_qubits(&mut self, new_num_qubits: usize) -> Result<(), cxx::Exception> {
        ffi::tableau_simulator_set_num_qubits(self.inner_mut(), new_num_qubits)
    }

    #[must_use]
    pub fn current_inverse_tableau(&self) -> Tableau {
        Tableau {
            inner: ffi::tableau_simulator_current_inverse_tableau(self.inner()),
        }
    }

    pub fn set_inverse_tableau(&mut self, tableau: &Tableau) {
        ffi::tableau_simulator_set_inverse_tableau(self.inner_mut(), tableau.inner());
    }

    #[must_use]
    pub fn current_measurement_record(&self) -> Vec<bool> {
        ffi::tableau_simulator_current_measurement_record(self.inner())
            .into_iter()
            .map(|bit| bit != 0)
            .collect()
    }

    pub fn try_do_circuit(&mut self, circuit: &Circuit) -> Result<(), cxx::Exception> {
        ffi::tableau_simulator_do_circuit(self.inner_mut(), circuit.inner())
    }

    pub fn reseed(&mut self, seed: u64) {
        ffi::tableau_simulator_reseed(self.inner_mut(), seed);
    }

    pub fn try_do_pauli_string(
        &mut self,
        pauli_string: &PauliString,
    ) -> Result<(), cxx::Exception> {
        ffi::tableau_simulator_do_pauli_string(self.inner_mut(), pauli_string.inner())
    }

    pub fn try_do_tableau(
        &mut self,
        tableau: &Tableau,
        targets: &[usize],
    ) -> Result<(), cxx::Exception> {
        ffi::tableau_simulator_do_tableau(self.inner_mut(), tableau.inner(), targets)
    }

    pub fn apply_gate(
        &mut self,
        gate: &str,
        targets: &[usize],
        args: &[f64],
    ) -> Result<(), cxx::Exception> {
        ffi::tableau_simulator_apply_gate(self.inner_mut(), gate, targets, args)
    }

    pub fn try_peek_bloch(&mut self, target: usize) -> Result<PauliString, cxx::Exception> {
        ffi::tableau_simulator_peek_bloch(self.inner_mut(), target)
            .map(|inner| PauliString { inner })
    }

    pub fn peek_axis(&mut self, axis: PauliAxis, target: usize) -> Result<i32, cxx::Exception> {
        ffi::tableau_simulator_peek_axis(self.inner_mut(), axis, target)
    }

    pub fn measure(&mut self, target: usize) -> bool {
        self.try_measure(target).expect("invalid qubit target")
    }

    pub fn try_measure(&mut self, target: usize) -> Result<bool, cxx::Exception> {
        ffi::tableau_simulator_measure(self.inner_mut(), target)
    }

    #[must_use]
    pub fn measure_many(&mut self, targets: &[usize]) -> Vec<bool> {
        self.try_measure_many(targets)
            .expect("invalid qubit target")
    }

    pub fn try_measure_many(&mut self, targets: &[usize]) -> Result<Vec<bool>, cxx::Exception> {
        Ok(
            ffi::tableau_simulator_measure_many(self.inner_mut(), targets)?
                .into_iter()
                .map(|bit| bit != 0)
                .collect(),
        )
    }

    pub fn peek_observable_expectation(
        &self,
        observable: &PauliString,
    ) -> Result<i32, cxx::Exception> {
        ffi::tableau_simulator_peek_observable_expectation(self.inner(), observable.inner())
    }

    pub fn measure_observable(
        &mut self,
        observable: &PauliString,
        flip_probability: f64,
    ) -> Result<bool, cxx::Exception> {
        ffi::tableau_simulator_measure_observable(
            self.inner_mut(),
            observable.inner(),
            flip_probability,
        )
    }

    pub fn postselect_observable(
        &mut self,
        observable: &PauliString,
        desired_value: bool,
    ) -> Result<(), cxx::Exception> {
        ffi::tableau_simulator_postselect_observable(
            self.inner_mut(),
            observable.inner(),
            desired_value,
        )
    }

    pub fn postselect_axis(
        &mut self,
        axis: PauliAxis,
        targets: &[usize],
        desired_value: bool,
    ) -> Result<(), cxx::Exception> {
        ffi::tableau_simulator_postselect_axis(self.inner_mut(), axis, targets, desired_value)
    }

    pub fn try_measure_kickback(
        &mut self,
        target: usize,
    ) -> Result<(bool, Option<PauliString>), cxx::Exception> {
        let data = ffi::tableau_simulator_measure_kickback(self.inner_mut(), target)?;
        let kickback = (!data.kickback.is_null()).then_some(PauliString {
            inner: data.kickback,
        });
        Ok((data.result, kickback))
    }
}

bridge_handle!(FlipSimulator, FrameSimulatorHandle, frame_simulator_clone);

impl FlipSimulator {
    pub fn try_new(
        batch_size: usize,
        disable_stabilizer_randomization: bool,
        num_qubits: usize,
        seed: u64,
    ) -> Result<Self, cxx::Exception> {
        ffi::new_frame_simulator(
            batch_size,
            disable_stabilizer_randomization,
            num_qubits,
            seed,
        )
        .map(|inner| Self { inner })
    }

    #[must_use]
    pub fn batch_size(&self) -> usize {
        ffi::frame_simulator_batch_size(self.inner())
    }

    #[must_use]
    pub fn num_qubits(&self) -> usize {
        ffi::frame_simulator_num_qubits(self.inner())
    }

    #[must_use]
    pub fn num_measurements(&self) -> usize {
        ffi::frame_simulator_num_measurements(self.inner())
    }

    #[must_use]
    pub fn num_detectors(&self) -> usize {
        ffi::frame_simulator_num_detectors(self.inner())
    }

    #[must_use]
    pub fn num_observables(&self) -> usize {
        ffi::frame_simulator_num_observables(self.inner())
    }

    pub fn clear(&mut self) {
        ffi::frame_simulator_clear(self.inner_mut());
    }

    pub fn try_do_circuit(&mut self, circuit: &Circuit) -> Result<(), cxx::Exception> {
        ffi::frame_simulator_do_circuit(self.inner_mut(), circuit.inner())
    }

    pub fn reseed(&mut self, seed: u64) {
        ffi::frame_simulator_reseed(self.inner_mut(), seed);
    }

    pub fn set_pauli_flip(
        &mut self,
        pauli: u8,
        qubit_index: i64,
        instance_index: i64,
    ) -> Result<(), cxx::Exception> {
        ffi::frame_simulator_set_pauli_flip(self.inner_mut(), pauli, qubit_index, instance_index)
    }

    pub fn peek_pauli_flips(&self) -> Result<Vec<PauliString>, cxx::Exception> {
        ffi::frame_simulator_peek_pauli_flips(self.inner()).map(owned_paulis)
    }

    pub fn peek_pauli_flip(&self, instance_index: i64) -> Result<PauliString, cxx::Exception> {
        ffi::frame_simulator_peek_pauli_flip(self.inner(), instance_index)
            .map(|inner| PauliString { inner })
    }

    pub fn broadcast_pauli_errors(
        &mut self,
        pauli: u8,
        mask: &[bool],
        mask_num_qubits: usize,
        p: f32,
    ) -> Result<(), cxx::Exception> {
        ffi::frame_simulator_broadcast_pauli_errors(
            self.inner_mut(),
            pauli,
            mask,
            mask_num_qubits,
            p,
        )
    }

    pub fn generate_bernoulli_samples(
        &mut self,
        num_samples: usize,
        p: f32,
        bit_packed: bool,
    ) -> Result<Vec<u8>, cxx::Exception> {
        ffi::frame_simulator_generate_bernoulli_samples(
            self.inner_mut(),
            num_samples,
            p,
            bit_packed,
        )
    }

    pub fn append_measurement_flips(
        &mut self,
        data: &[u8],
        num_measurements: usize,
        bit_packed: bool,
    ) -> Result<(), cxx::Exception> {
        ffi::frame_simulator_append_measurement_flips(
            self.inner_mut(),
            data,
            num_measurements,
            bit_packed,
        )
    }

    pub fn get_flips(
        &self,
        kind: FlipTableKind,
        bit_packed: bool,
        transpose: bool,
    ) -> Result<BitTableData, cxx::Exception> {
        ffi::frame_simulator_get_flips(self.inner(), kind, bit_packed, transpose)
    }
}
