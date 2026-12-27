use crate::{Circuit, FlowData, FlowRef, PackedTableau, PauliAxis, check_slice, ffi};

impl<'a> FlowRef<'a> {
    pub fn new(
        input: &'a PauliString,
        output: &'a PauliString,
        measurements: &'a [i32],
        observables: &'a [u64],
    ) -> Self {
        Self {
            input: input.inner(),
            output: output.inner(),
            measurements,
            observables,
        }
    }
}

impl FlowData {
    pub fn into_parts(self) -> (String, PauliString, PauliString, Vec<i32>, Vec<u64>) {
        (
            self.text,
            PauliString { inner: self.input },
            PauliString { inner: self.output },
            self.measurements,
            self.observables,
        )
    }
}

pub(crate) fn owned_paulis(values: Vec<ffi::OwnedPauliString>) -> Vec<PauliString> {
    values
        .into_iter()
        .map(|p| PauliString { inner: p.inner })
        .collect()
}

bridge_handle!(Tableau, TableauHandle, tableau_clone, tableau_equals);

impl Tableau {
    pub fn try_new(num_qubits: usize) -> Result<Self, cxx::Exception> {
        ffi::new_tableau(num_qubits).map(|inner| Self { inner })
    }

    pub fn try_random(num_qubits: usize) -> Result<Self, cxx::Exception> {
        ffi::tableau_random(num_qubits).map(|inner| Self { inner })
    }

    pub fn try_iter_all(
        num_qubits: usize,
        unsigned: bool,
    ) -> Result<TableauIterator, cxx::Exception> {
        ffi::tableau_iter_all(num_qubits, unsigned).map(|inner| TableauIterator { inner })
    }

    pub fn from_named_gate(name: &str) -> Result<Self, cxx::Exception> {
        ffi::tableau_from_named_gate(name).map(|inner| Self { inner })
    }

    pub fn from_state_vector_data(
        state_vector: &[f32],
        endian: &str,
    ) -> Result<Self, cxx::Exception> {
        ffi::tableau_from_state_vector_data(state_vector, endian).map(|inner| Self { inner })
    }

    pub fn from_unitary_matrix_data(matrix: &[f32], endian: &str) -> Result<Self, cxx::Exception> {
        ffi::tableau_from_unitary_matrix_data(matrix, endian).map(|inner| Self { inner })
    }

    /// Exports the four row-major quadrants and two sign vectors as packed bits.
    pub fn to_packed(&self) -> Result<PackedTableau, cxx::Exception> {
        ffi::tableau_to_packed(self.inner())
    }

    /// Imports packed quadrants and signs, checking their lengths and commutation relations.
    pub fn from_packed(
        x2x: &[u8],
        x2z: &[u8],
        z2x: &[u8],
        z2z: &[u8],
        x_signs: &[u8],
        z_signs: &[u8],
        num_qubits: usize,
    ) -> Result<Self, cxx::Exception> {
        ffi::tableau_from_packed(x2x, x2z, z2x, z2z, x_signs, z_signs, num_qubits)
            .map(|inner| Self { inner })
    }

    pub fn from_conjugated_generator_texts(
        xs: &[String],
        zs: &[String],
    ) -> Result<Self, cxx::Exception> {
        ffi::tableau_from_conjugated_generator_texts(xs, zs).map(|inner| Self { inner })
    }

    pub fn from_stabilizer_texts(
        stabilizers: &[String],
        allow_redundant: bool,
        allow_underconstrained: bool,
    ) -> Result<Self, cxx::Exception> {
        ffi::tableau_from_stabilizer_texts(stabilizers, allow_redundant, allow_underconstrained)
            .map(|inner| Self { inner })
    }

    pub fn then(&self, second: &Self) -> Result<Self, cxx::Exception> {
        ffi::tableau_then(self.inner(), second.inner()).map(|inner| Self { inner })
    }

    #[must_use]
    pub fn num_qubits(&self) -> usize {
        ffi::tableau_num_qubits(self.inner())
    }

    pub fn try_add(&self, other: &Self) -> Result<Self, cxx::Exception> {
        ffi::tableau_add(self.inner(), other.inner()).map(|inner| Self { inner })
    }

    pub fn try_add_assign(&mut self, other: &Self) -> Result<(), cxx::Exception> {
        ffi::tableau_add_assign(self.inner_mut(), other.inner())
    }

    pub fn append(&mut self, gate: &Self, targets: &[usize]) -> Result<(), cxx::Exception> {
        ffi::tableau_append(self.inner_mut(), gate.inner(), targets)
    }

    pub fn prepend(&mut self, gate: &Self, targets: &[usize]) -> Result<(), cxx::Exception> {
        ffi::tableau_prepend(self.inner_mut(), gate.inner(), targets)
    }

    #[must_use]
    pub fn inverse(&self, unsigned_only: bool) -> Self {
        Self {
            inner: ffi::tableau_inverse(self.inner(), unsigned_only),
        }
    }

    #[must_use]
    pub fn raised_to(&self, exponent: i64) -> Self {
        Self {
            inner: ffi::tableau_raised_to(self.inner(), exponent),
        }
    }

    pub fn sign(&self, axis: PauliAxis, target: usize) -> Result<i32, cxx::Exception> {
        ffi::tableau_sign(self.inner(), axis, target)
    }

    pub fn output_pauli(
        &self,
        axis: PauliAxis,
        input: usize,
        output: usize,
        inverse: bool,
    ) -> Result<u8, cxx::Exception> {
        ffi::tableau_output_pauli(self.inner(), axis, input, output, inverse)
    }

    pub fn output(
        &self,
        axis: PauliAxis,
        target: usize,
        inverse: bool,
        unsigned_only: bool,
    ) -> Result<PauliString, cxx::Exception> {
        ffi::tableau_output(self.inner(), axis, target, inverse, unsigned_only)
            .map(|inner| PauliString { inner })
    }

    pub fn try_conjugate_pauli_string(
        &self,
        pauli_string: &PauliString,
    ) -> Result<PauliString, cxx::Exception> {
        ffi::tableau_conjugate_pauli_string(self.inner(), pauli_string.inner())
            .map(|inner| PauliString { inner })
    }

    pub fn conjugate_pauli_string_within(
        &self,
        pauli_string: &PauliString,
        targets: &[usize],
        inverse: bool,
    ) -> Result<PauliString, cxx::Exception> {
        ffi::tableau_conjugate_pauli_string_within(
            self.inner(),
            pauli_string.inner(),
            targets,
            inverse,
        )
        .map(|inner| PauliString { inner })
    }

    pub fn to_stabilizers(&self, canonicalize: bool) -> Result<Vec<PauliString>, cxx::Exception> {
        ffi::tableau_to_stabilizers(self.inner(), canonicalize).map(owned_paulis)
    }

    pub fn to_circuit(&self, method: &str) -> Result<Circuit, cxx::Exception> {
        ffi::tableau_to_circuit(self.inner(), method).map(|inner| Circuit { inner })
    }

    pub fn to_pauli_string(&self) -> Result<PauliString, cxx::Exception> {
        ffi::tableau_to_pauli_string(self.inner()).map(|inner| PauliString { inner })
    }

    #[must_use]
    pub fn to_text(&self) -> String {
        ffi::tableau_to_string(self.inner())
    }

    #[must_use]
    pub fn to_repr_text(&self) -> String {
        ffi::tableau_to_repr(self.inner())
    }

    pub fn to_unitary_matrix_data(&self, endian: &str) -> Result<Vec<f32>, cxx::Exception> {
        ffi::tableau_to_unitary_matrix_data(self.inner(), endian)
    }

    pub fn to_state_vector_data(&self, endian: &str) -> Result<Vec<f32>, cxx::Exception> {
        ffi::tableau_to_state_vector_data(self.inner(), endian)
    }
}

bridge_handle!(
    PauliString,
    PauliStringHandle,
    pauli_string_clone,
    pauli_string_equals
);

impl PauliString {
    pub fn try_new(num_qubits: usize) -> Result<Self, cxx::Exception> {
        ffi::new_pauli_string(num_qubits).map(|inner| Self { inner })
    }

    /// Parses dense or sparse Stim text, returning the imaginary flag separately.
    pub fn from_flex_text(text: &str) -> Result<(Self, bool), cxx::Exception> {
        let mut imag = false;
        let inner = ffi::pauli_string_from_flex_text(text, &mut imag)?;
        Ok((Self { inner }, imag))
    }

    pub fn try_random_with_phase(num_qubits: usize) -> Result<(Self, bool), cxx::Exception> {
        let mut imag = false;
        let inner = ffi::pauli_string_random_with_phase(num_qubits, &mut imag)?;
        Ok((Self { inner }, imag))
    }

    pub fn set_sign(&mut self, negative: bool) {
        ffi::pauli_string_set_sign(self.inner_mut(), negative);
    }

    /// Multiplies or concatenates two signed strings. Returns the new imaginary flag.
    #[must_use]
    pub fn product_assign(&mut self, imag: bool, rhs: &Self, rhs_imag: bool, tensor: bool) -> bool {
        ffi::pauli_string_product_assign(self.inner_mut(), imag, rhs.inner(), rhs_imag, tensor)
            .expect("invalid Pauli product")
    }

    /// Computes a tensor power in place. Returns the new imaginary flag.
    #[must_use]
    pub fn repeat_assign(&mut self, imag: bool, power: usize) -> bool {
        ffi::pauli_string_repeat_assign(self.inner_mut(), imag, power)
            .expect("invalid Pauli tensor power")
    }

    /// Borrows the packed X and Z bits until the next mutation.
    #[must_use]
    pub fn packed_bits(&self) -> (&[u8], &[u8]) {
        (
            ffi::pauli_string_packed_bits(self.inner(), false),
            ffi::pauli_string_packed_bits(self.inner(), true),
        )
    }

    /// Builds a Pauli string from little-endian packed X and Z bits.
    pub fn from_packed(
        xs: &[u8],
        zs: &[u8],
        num_qubits: usize,
        negative: bool,
    ) -> Result<Self, cxx::Exception> {
        ffi::pauli_string_from_packed(xs, zs, num_qubits, negative).map(|inner| Self { inner })
    }

    pub fn conjugate_circuit(
        &self,
        circuit: &Circuit,
        inverse: bool,
    ) -> Result<Self, cxx::Exception> {
        ffi::pauli_string_conjugate_circuit(self.inner(), circuit.inner(), inverse)
            .map(|inner| Self { inner })
    }

    pub fn try_random(num_qubits: usize) -> Result<Self, cxx::Exception> {
        ffi::pauli_string_random(num_qubits).map(|inner| Self { inner })
    }

    pub fn try_iter_all(
        num_qubits: usize,
        min_weight: usize,
        max_weight: usize,
        allow_x: bool,
        allow_y: bool,
        allow_z: bool,
    ) -> Result<PauliStringIterator, cxx::Exception> {
        ffi::pauli_string_iter_all(
            num_qubits, min_weight, max_weight, allow_x, allow_y, allow_z,
        )
        .map(|inner| PauliStringIterator { inner })
    }

    #[must_use]
    pub fn num_qubits(&self) -> usize {
        ffi::pauli_string_num_qubits(self.inner())
    }

    #[must_use]
    pub fn weight(&self) -> usize {
        ffi::pauli_string_weight(self.inner())
    }

    pub fn get_item(&self, index: i64) -> Result<u8, cxx::Exception> {
        ffi::pauli_string_get_item(self.inner(), index)
    }

    pub fn set_item(&mut self, index: i64, new_pauli: u8) -> Result<(), cxx::Exception> {
        ffi::pauli_string_set_item(self.inner_mut(), index, new_pauli)
    }

    pub fn get_slice(&self, start: i64, step: i64, slice_length: i64) -> PauliString {
        check_slice(self.num_qubits(), start, step, slice_length);
        PauliString {
            inner: ffi::pauli_string_get_slice(self.inner(), start, step, slice_length),
        }
    }

    #[must_use]
    pub fn commutes(&self, other: &Self) -> bool {
        ffi::pauli_string_commutes(self.inner(), other.inner())
    }

    pub fn pauli_indices(&self, included_paulis: &str) -> Result<Vec<u64>, cxx::Exception> {
        ffi::pauli_string_pauli_indices(self.inner(), included_paulis)
    }

    pub fn sign_code(&self) -> i32 {
        ffi::pauli_string_sign_code(self.inner())
    }

    pub fn try_to_tableau(&self) -> Result<Tableau, cxx::Exception> {
        ffi::pauli_string_to_tableau(self.inner()).map(|inner| Tableau { inner })
    }

    #[must_use]
    pub fn to_text(&self) -> String {
        ffi::pauli_string_to_string(self.inner())
    }
}

bridge_handle!(
    CliffordString,
    CliffordStringHandle,
    clifford_string_clone,
    clifford_string_equals
);

impl CliffordString {
    #[must_use]
    pub fn new(num_qubits: usize) -> Self {
        Self::try_new(num_qubits).expect("invalid Clifford string dimensions")
    }

    pub fn try_new(num_qubits: usize) -> Result<Self, cxx::Exception> {
        ffi::new_clifford_string(num_qubits).map(|inner| Self { inner })
    }

    pub fn from_text(text: &str) -> Result<Self, cxx::Exception> {
        ffi::clifford_string_from_text(text).map(|inner| Self { inner })
    }

    #[must_use]
    pub fn from_pauli_string(pauli_string: &PauliString) -> Self {
        Self {
            inner: ffi::clifford_string_from_pauli_string(pauli_string.inner()),
        }
    }

    pub fn from_circuit(circuit: &Circuit) -> Result<Self, cxx::Exception> {
        ffi::clifford_string_from_circuit(circuit.inner()).map(|inner| Self { inner })
    }

    pub fn try_random(num_qubits: usize) -> Result<Self, cxx::Exception> {
        ffi::clifford_string_random(num_qubits).map(|inner| Self { inner })
    }

    #[must_use]
    pub fn all_cliffords_string() -> Self {
        Self {
            inner: ffi::clifford_string_all_cliffords_string(),
        }
    }

    #[must_use]
    pub fn num_qubits(&self) -> usize {
        ffi::clifford_string_num_qubits(self.inner())
    }

    pub fn get_item_name(&self, index: i64) -> Result<String, cxx::Exception> {
        ffi::clifford_string_get_item_name(self.inner(), index)
    }

    pub fn set_item(&mut self, index: i64, gate: &str) -> Result<(), cxx::Exception> {
        ffi::clifford_string_set_item(self.inner_mut(), index, gate)
    }

    #[must_use]
    pub fn get_slice(&self, start: i64, step: i64, slice_length: i64) -> Self {
        check_slice(self.num_qubits(), start, step, slice_length);
        Self {
            inner: ffi::clifford_string_get_slice(self.inner(), start, step, slice_length),
        }
    }

    #[must_use]
    pub fn add(&self, other: &Self) -> Self {
        Self {
            inner: ffi::clifford_string_add(self.inner(), other.inner())
                .expect("invalid Clifford string operation"),
        }
    }

    pub fn add_assign(&mut self, other: &Self) {
        ffi::clifford_string_add_assign(self.inner_mut(), other.inner())
            .expect("invalid Clifford string operation");
    }

    #[must_use]
    pub fn mul_clifford(&self, other: &Self) -> Self {
        Self {
            inner: ffi::clifford_string_mul(self.inner(), other.inner())
                .expect("invalid Clifford string operation"),
        }
    }

    pub fn mul_assign_clifford(&mut self, other: &Self) {
        ffi::clifford_string_mul_assign(self.inner_mut(), other.inner())
            .expect("invalid Clifford string operation");
    }

    pub fn repeat(&self, repetitions: u64) -> Result<Self, cxx::Exception> {
        ffi::clifford_string_repeat(self.inner(), repetitions).map(|inner| Self { inner })
    }

    pub fn repeat_assign(&mut self, repetitions: u64) -> Result<(), cxx::Exception> {
        ffi::clifford_string_repeat_assign(self.inner_mut(), repetitions)
    }

    #[must_use]
    pub fn pow(&self, exponent: i64) -> Self {
        Self {
            inner: ffi::clifford_string_pow(self.inner(), exponent),
        }
    }

    pub fn ipow(&mut self, exponent: i64) {
        ffi::clifford_string_ipow(self.inner_mut(), exponent);
    }

    pub fn axis_outputs(&self, axis: PauliAxis) -> (PauliString, Vec<u8>) {
        let out =
            ffi::clifford_string_axis_outputs(self.inner(), axis).expect("invalid Clifford axis");
        (PauliString { inner: out.paulis }, out.signs)
    }

    #[must_use]
    pub fn to_text(&self) -> String {
        ffi::clifford_string_to_string(self.inner())
    }

    #[must_use]
    pub fn to_repr_text(&self) -> String {
        ffi::clifford_string_to_repr(self.inner())
    }
}

bridge_handle!(
    TableauIterator,
    TableauIteratorHandle,
    tableau_iterator_clone
);

impl Iterator for TableauIterator {
    type Item = Tableau;

    fn next(&mut self) -> Option<Self::Item> {
        let inner = ffi::tableau_iterator_next(self.inner_mut());
        if inner.is_null() {
            None
        } else {
            Some(Tableau { inner })
        }
    }
}

bridge_handle!(
    PauliStringIterator,
    PauliStringIteratorHandle,
    pauli_string_iterator_clone
);

impl Iterator for PauliStringIterator {
    type Item = PauliString;

    fn next(&mut self) -> Option<Self::Item> {
        let inner = ffi::pauli_string_iterator_next(self.inner_mut());
        if inner.is_null() {
            None
        } else {
            Some(PauliString { inner })
        }
    }
}
