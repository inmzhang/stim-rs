use crate::common::bit_packing::contiguous_slice;
use std::fmt::{self, Display, Formatter};
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg};
use std::str::FromStr;

use ndarray::{Array1, ArrayView1};

/// A single Pauli operator value accepted by [`PauliString::set`].
///
/// `PauliValue` provides a type-safe way to specify individual Pauli operators
/// when mutating entries of a [`PauliString`]. It supports two encodings that
/// mirror the conventions used throughout the Stim ecosystem:
///
/// - **Numeric codes** (`0` = I, `1` = X, `2` = Y, `3` = Z) — the same
///   integer encoding returned by [`PauliString::get`] and used internally in
///   the XZ bit representation.
/// - **Character symbols** (`'I'`, `'_'`, `'X'`, `'Y'`, `'Z'`) — the
///   human-readable characters used in Pauli string text notation. The
///   underscore `'_'` is an alias for `'I'` (identity). Lowercase `x`, `y` and
///   `z` also work.
///
/// You rarely need to construct `PauliValue` directly. Thanks to the blanket
/// `From<u8>` and `From<char>` implementations, you can pass a `u8` or `char`
/// directly to any method that expects `impl Into<PauliValue>`.
///
/// # Examples
///
/// ```
/// let mut p = stim::PauliString::new(3);
///
/// // Set via numeric code
/// p.set(0, 1u8).unwrap();   // qubit 0 → X
///
/// // Set via character symbol
/// p.set(1, 'Y').unwrap();   // qubit 1 → Y
/// p.set(2, '_').unwrap();   // qubit 2 → I (identity)
///
/// assert_eq!(p.to_string(), "+XY_");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PauliValue {
    /// A numeric Pauli code using the XZ encoding: `0` = I (identity),
    /// `1` = X, `2` = Y, `3` = Z. Values outside `0..=3` will produce
    /// an error when passed to [`PauliString::set`].
    Code(u8),
    /// A character Pauli symbol. Accepted characters are `'I'`, `'_'`
    /// (both meaning identity), `'X'`, `'Y'` and `'Z'` (upper or lower case). Any other
    /// character will produce an error when passed to [`PauliString::set`].
    Symbol(char),
}

impl PauliValue {
    /// Validates a Pauli and returns its numeric code (I=0, X=1, Y=2, Z=3).
    pub fn code(self) -> crate::Result<u8> {
        match self {
            Self::Code(value @ 0..=3) => Ok(value),
            Self::Symbol('_' | 'I') => Ok(0),
            Self::Symbol('X' | 'x') => Ok(1),
            Self::Symbol('Y' | 'y') => Ok(2),
            Self::Symbol('Z' | 'z') => Ok(3),
            _ => Err(crate::StimError::new(
                "Need pauli in ['I', 'X', 'Y', 'Z', 0, 1, 2, 3, '_'].",
            )),
        }
    }
}

/// The unit complex phase carried by a [`PauliString`].
///
/// A Pauli string's global phase is always one of the four unit complex
/// numbers `{+1, +i, −1, −i}`. This enum represents that phase factor and
/// provides conversions to [`crate::Complex32`] for use in matrix
/// computations.
///
/// In the Stim model, every [`PauliString`] stores its phase as the
/// combination of a real sign (`±1`) and an imaginary flag. The four
/// resulting possibilities are exactly the four variants of `PauliPhase`.
///
/// When the phase is real (`+1` or `−1`), the Pauli string is Hermitian
/// (i.e., it equals its own conjugate transpose). Imaginary phases (`+i`
/// or `−i`) arise from products of non-commuting Paulis — for example,
/// `X · Y = iZ`.
///
/// # Relationship to `PauliString` methods
///
/// - [`PauliString::phase`] returns this enum.
/// - [`PauliString::complex_phase`] returns the equivalent
///   [`crate::Complex32`] value.
/// - [`PauliString::has_imaginary_phase`] is a convenience shortcut for
///   [`PauliPhase::is_imaginary`].
///
/// # Examples
///
/// ```
/// use stim::{PauliPhase, PauliString};
///
/// let p = "-iXYZ".parse::<PauliString>().unwrap();
/// assert_eq!(p.phase(), PauliPhase::NegativeImaginary);
/// assert!(p.has_imaginary_phase());
///
/// let q = "+X".parse::<PauliString>().unwrap();
/// assert_eq!(q.phase(), PauliPhase::Positive);
/// assert!(!q.has_imaginary_phase());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PauliPhase {
    /// The phase `+1`. The Pauli string is Hermitian with positive sign.
    Positive,
    /// The phase `+i`. The Pauli string is non-Hermitian.
    PositiveImaginary,
    /// The phase `-1`. The Pauli string is Hermitian with negative sign.
    Negative,
    /// The phase `-i`. The Pauli string is non-Hermitian.
    NegativeImaginary,
}

impl PauliPhase {
    fn from_real_sign(sign: i32) -> crate::Result<Self> {
        match sign {
            1 => Ok(Self::Positive),
            -1 => Ok(Self::Negative),
            _ => Err(crate::StimError::new("sign must be +1 or -1")),
        }
    }

    fn is_negative(self) -> bool {
        matches!(self, Self::Negative | Self::NegativeImaginary)
    }

    /// Returns the phase as a complex number.
    ///
    /// Converts this `PauliPhase` variant into its corresponding unit complex
    /// value as a [`crate::Complex32`]:
    ///
    /// | Variant                | Complex value |
    /// |------------------------|---------------|
    /// | `Positive`             | `1 + 0i`      |
    /// | `PositiveImaginary`    | `0 + 1i`      |
    /// | `Negative`             | `-1 + 0i`     |
    /// | `NegativeImaginary`    | `0 - 1i`      |
    ///
    /// This is useful when you need the numeric phase factor for matrix
    /// arithmetic — for example, when constructing the unitary matrix of
    /// a Pauli string.
    ///
    /// # Examples
    ///
    /// ```
    /// use stim::PauliPhase;
    ///
    /// assert_eq!(
    ///     PauliPhase::PositiveImaginary.as_complex32(),
    ///     stim::Complex32::new(0.0, 1.0),
    /// );
    /// assert_eq!(
    ///     PauliPhase::Negative.as_complex32(),
    ///     stim::Complex32::new(-1.0, 0.0),
    /// );
    /// ```
    #[must_use]
    pub fn as_complex32(self) -> crate::Complex32 {
        match self {
            Self::Positive => crate::Complex32::new(1.0, 0.0),
            Self::PositiveImaginary => crate::Complex32::new(0.0, 1.0),
            Self::Negative => crate::Complex32::new(-1.0, 0.0),
            Self::NegativeImaginary => crate::Complex32::new(0.0, -1.0),
        }
    }

    /// Returns whether the phase is imaginary (`±i`).
    ///
    /// A Pauli string with an imaginary phase is non-Hermitian, meaning it
    /// does not equal its own conjugate transpose. Imaginary phases arise
    /// naturally when multiplying non-commuting Pauli operators (e.g.,
    /// `X · Y = iZ`).
    ///
    /// Returns `true` for [`PauliPhase::PositiveImaginary`] and
    /// [`PauliPhase::NegativeImaginary`]; `false` for [`PauliPhase::Positive`]
    /// and [`PauliPhase::Negative`].
    ///
    /// # Examples
    ///
    /// ```
    /// use stim::PauliPhase;
    ///
    /// assert!(PauliPhase::PositiveImaginary.is_imaginary());
    /// assert!(PauliPhase::NegativeImaginary.is_imaginary());
    /// assert!(!PauliPhase::Positive.is_imaginary());
    /// assert!(!PauliPhase::Negative.is_imaginary());
    /// ```
    #[must_use]
    pub fn is_imaginary(self) -> bool {
        matches!(self, Self::PositiveImaginary | Self::NegativeImaginary)
    }
}

impl From<u8> for PauliValue {
    fn from(value: u8) -> Self {
        Self::Code(value)
    }
}

impl From<char> for PauliValue {
    fn from(value: char) -> Self {
        Self::Symbol(value)
    }
}

/// The type of Clifford operation used to conjugate a [`PauliString`].
///
/// In the stabilizer formalism, Clifford operations act on Pauli strings by
/// *conjugation*: given a Clifford unitary *U* and a Pauli string *P*, the
/// conjugated Pauli string is *U · P · U†*. This is the central operation
/// that makes Pauli tracking and stabilizer simulation efficient — rather
/// than manipulating exponentially large state vectors, Clifford operations
/// simply map Pauli strings to other Pauli strings.
///
/// `PauliStringConjugation` enumerates the three sources from which a
/// Clifford conjugation can be performed:
///
/// - **Circuit**: Apply every instruction in a [`crate::Circuit`]. A measurement
///   that anticommutes with the observable returns an error.
/// - **Instruction**: Apply a single [`crate::CircuitInstruction`].
/// - **Tableau**: Apply a [`crate::Tableau`] to specific target qubits.
///
/// You rarely need to construct this enum yourself. It implements
/// [`From`] conversions for each variant, so you can pass a `&Circuit`,
/// `&CircuitInstruction`, or `(&Tableau, &[usize])` directly to
/// [`PauliString::after`] and [`PauliString::before`].
///
/// # Forward vs. backward conjugation
///
/// - [`PauliString::after`] performs *forward* (Heisenberg-picture)
///   conjugation: "what does this Pauli string become *after* the
///   operation is applied?"
/// - [`PauliString::before`] performs *backward* conjugation: "what
///   Pauli string *before* the operation is equivalent to this one
///   after?"
///
/// # Examples
///
/// ```
/// let p = "_XYZ".parse::<stim::PauliString>().unwrap();
/// let cz = stim::Tableau::from_named_gate("CZ").unwrap();
///
/// // Pass a (&Tableau, &[usize]) tuple — it converts automatically.
/// let result = p.after((&cz, &[0, 1][..])).unwrap();
/// assert_eq!(result, "+ZXYZ".parse::<stim::PauliString>().unwrap());
/// ```
#[derive(Debug)]
pub enum PauliStringConjugation<'a> {
    /// Conjugate through a circuit whose operations leave the Pauli well defined.
    Circuit(&'a crate::Circuit),
    /// Conjugate through a single Clifford instruction (e.g., a gate
    /// applied to specific qubits).
    Instruction(&'a crate::CircuitInstruction),
    /// Conjugate through a Clifford tableau applied to an explicit set of
    /// target qubit indices.
    Tableau {
        /// The Clifford tableau to conjugate through.
        tableau: &'a crate::Tableau,
        /// The qubit indices the tableau acts on, in order. The length
        /// must match the number of qubits in the tableau.
        targets: &'a [usize],
    },
}

impl<'a> From<&'a crate::Circuit> for PauliStringConjugation<'a> {
    fn from(value: &'a crate::Circuit) -> Self {
        Self::Circuit(value)
    }
}

impl<'a> From<&'a crate::CircuitInstruction> for PauliStringConjugation<'a> {
    fn from(value: &'a crate::CircuitInstruction) -> Self {
        Self::Instruction(value)
    }
}

impl<'a> From<(&'a crate::Tableau, &'a [usize])> for PauliStringConjugation<'a> {
    fn from(value: (&'a crate::Tableau, &'a [usize])) -> Self {
        Self::Tableau {
            tableau: value.0,
            targets: value.1,
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
/// A signed tensor product of Pauli operators (e.g., `+X ⊗ Y ⊗ Z` or `-iX ⊗ I ⊗ Z`).
///
/// A `PauliString` represents a collection of single-qubit Pauli operators
/// (I, X, Y, Z) applied to a sequence of qubits, together with a global phase
/// factor drawn from the set `{+1, +i, −1, −i}`. Pauli strings are fundamental
/// objects in the **stabilizer formalism** of quantum error correction: every
/// stabilizer code is defined by a group of commuting Pauli strings (the
/// *stabilizer generators*), and the errors that the code can detect and
/// correct are also described as Pauli strings.
///
/// # Representation
///
/// Internally, each qubit's Pauli operator is encoded using two bits (the "XZ
/// encoding"):
///
/// | Pauli | X bit | Z bit |
/// |-------|-------|-------|
/// | I     | 0     | 0     |
/// | X     | 1     | 0     |
/// | Y     | 1     | 1     |
/// | Z     | 0     | 1     |
///
/// This encoding is efficient and naturally captures the algebraic structure
/// of the Pauli group. The global phase is stored as a real sign (`±1`)
/// combined with an imaginary flag, yielding the four unit complex phases
/// represented by [`PauliPhase`].
///
/// # Text notation
///
/// Pauli strings can be created from a human-readable text format. A text
/// representation begins with an optional sign prefix (`+`, `-`, `i`, `+i`,
/// or `-i`) followed by a sequence of Pauli characters (`I`, `_`, `X`, `Y`,
/// `Z`), where `_` is an alias for `I` (identity). For example:
///
/// - `"+XYZ"` — a 3-qubit Pauli string with phase `+1`
/// - `"-iX_Z"` — a 3-qubit Pauli string with phase `−i`
/// - `"XXXX"` — phase defaults to `+1` when omitted
/// - `"X1*Y1*Z3"` — a sparse product, equivalent to `"+i_Z_Z"`
///
/// # Key operations
///
/// - **Creation**: [`PauliString::new`] (identity), [`FromStr`](std::str::FromStr)
///   / `"XYZ".parse::<PauliString>()` (parse from string), [`PauliString::random`] (uniformly random),
///   [`PauliString::from_ndarray`] / [`PauliString::from_ndarray_bit_packed`]
///   (from X/Z indicator arrays), [`PauliString::from_unitary_matrix`]
///   (infer from a unitary matrix).
/// - **Indexing**: [`PauliString::get`] and [`PauliString::set`] read and
///   write individual Pauli entries using numeric codes or character symbols.
///   [`PauliString::slice`] extracts sub-strings with Python-style slice
///   semantics.
/// - **Algebra**: The `+` operator computes tensor products (concatenation
///   with sign multiplication). The unary `-` operator negates the phase.
///   The `*` operator multiplies Paulis in order, scales by a [`PauliPhase`],
///   or repeats the string (tensor power) when given a `u64`.
/// - **Conjugation**: [`PauliString::after`] and [`PauliString::before`]
///   conjugate the Pauli string through Clifford operations (circuits,
///   instructions, or tableaux), which is the core operation of Pauli
///   tracking in stabilizer simulation.
/// - **Queries**: [`PauliString::weight`] counts non-identity terms,
///   [`PauliString::commutes`] checks commutativity with another Pauli
///   string, and [`PauliString::pauli_indices`] finds positions of
///   specified Pauli types.
/// - **Conversion**: [`PauliString::to_unitary_matrix`] builds the full
///   unitary matrix, [`PauliString::to_tableau`] wraps the Pauli string
///   as a Clifford tableau, and [`PauliString::to_ndarray`] /
///   [`PauliString::to_ndarray_bit_packed`] export to X/Z bit arrays.
///
/// # Examples
///
/// ```
/// use stim::PauliString;
///
/// // Create from text and inspect properties
/// let p = "-XYZ".parse::<PauliString>().unwrap();
/// assert_eq!(p.num_qubits(), 3);
/// assert_eq!(p.weight(), 3);
/// assert_eq!(p.phase(), stim::PauliPhase::Negative);
///
/// // Tensor product via the + operator
/// let a = "X".parse::<PauliString>().unwrap();
/// let b = "YZ".parse::<PauliString>().unwrap();
/// assert_eq!((a + b).to_string(), "+XYZ");
///
/// // Identity Pauli string
/// let id = PauliString::new(5);
/// assert_eq!(id.to_string(), "+_____");
/// assert_eq!(id.weight(), 0);
/// ```
pub struct PauliString {
    pub(crate) inner: stim_cxx::PauliString,
    pub(crate) imag: bool,
}

impl PauliString {
    pub(crate) fn from_real(inner: stim_cxx::PauliString) -> Self {
        Self { inner, imag: false }
    }

    fn phase_code(&self) -> u8 {
        (u8::from(self.imag)) | (u8::from(self.sign() < 0) << 1)
    }

    fn phase_from_code(code: u8) -> PauliPhase {
        match code & 3 {
            0 => PauliPhase::Positive,
            1 => PauliPhase::PositiveImaginary,
            2 => PauliPhase::Negative,
            _ => PauliPhase::NegativeImaginary,
        }
    }

    fn unit_phase_code(value: crate::Complex32) -> crate::Result<u8> {
        let close = |a: f32, b: f32| (a - b).abs() < 1e-6;
        if close(value.re, 1.0) && close(value.im, 0.0) {
            Ok(0)
        } else if close(value.re, 0.0) && close(value.im, 1.0) {
            Ok(1)
        } else if close(value.re, -1.0) && close(value.im, 0.0) {
            Ok(2)
        } else if close(value.re, 0.0) && close(value.im, -1.0) {
            Ok(3)
        } else {
            Err(crate::StimError::new("divisor not in (1, -1, 1j, -1j)"))
        }
    }

    fn ordered_mask(bits: usize, num_qubits: usize, endian: crate::Endian) -> usize {
        if endian.is_little() || num_qubits == 0 {
            bits
        } else {
            bits.reverse_bits() >> (usize::BITS as usize - num_qubits)
        }
    }

    /// Creates an identity Pauli string over `num_qubits` qubits.
    ///
    /// # Examples
    ///
    /// ```
    /// let p = stim::PauliString::new(3);
    /// assert_eq!(p.to_string(), "+___");
    /// assert_eq!(p.weight(), 0);
    /// ```
    #[must_use]
    pub fn new(num_qubits: usize) -> Self {
        Self::try_new(num_qubits).expect("invalid Pauli string dimensions")
    }

    /// Builds an identity Pauli string with checked dimensions.
    pub fn try_new(num_qubits: usize) -> crate::Result<Self> {
        Ok(Self::from_real(stim_cxx::PauliString::try_new(num_qubits)?))
    }

    /// Builds a dense string from Pauli codes or characters in qubit order.
    ///
    /// ```
    /// let p = stim::PauliString::from_paulis([0u8, 1, 2, 3]).unwrap();
    /// assert_eq!(p.to_string(), "+_XYZ");
    /// ```
    pub fn from_paulis<P: Into<PauliValue>>(
        paulis: impl IntoIterator<Item = P>,
    ) -> crate::Result<Self> {
        Self::from_indexed_paulis(paulis.into_iter().enumerate())
    }

    /// Builds a string from (qubit, Pauli) pairs, including an owned map.
    /// Unspecified qubits are identities. Conflicting non-identity entries fail.
    ///
    /// ```
    /// let p = stim::PauliString::from_indexed_paulis([(4, 'Z'), (1, 'X')]).unwrap();
    /// assert_eq!(p.to_string(), "+_X__Z");
    /// ```
    pub fn from_indexed_paulis<P: Into<PauliValue>>(
        entries: impl IntoIterator<Item = (usize, P)>,
    ) -> crate::Result<Self> {
        let mut xs = Vec::<u8>::new();
        let mut zs = Vec::<u8>::new();
        let mut num_qubits = 0;
        for (index, pauli) in entries {
            let code = pauli.into().code()?;
            if index >= isize::MAX as usize {
                return Err(crate::StimError::new("Pauli index out of range"));
            }
            num_qubits = num_qubits.max(index + 1);
            let byte = index / 8;
            let mask = 1 << (index % 8);
            if byte >= xs.len() {
                for bits in [&mut xs, &mut zs] {
                    bits.try_reserve(byte + 1 - bits.len())
                        .map_err(|_| crate::StimError::new("too many qubits"))?;
                    bits.resize(byte + 1, 0);
                }
            }
            if code == 0 {
                continue;
            }
            let x = if matches!(code, 1 | 2) { mask } else { 0 };
            let z = if matches!(code, 2 | 3) { mask } else { 0 };
            let old = (xs[byte] & mask, zs[byte] & mask);
            if old != (0, 0) && old != (x, z) {
                return Err(crate::StimError::new(format!(
                    "conflicting Paulis at qubit {index}"
                )));
            }
            xs[byte] |= x;
            zs[byte] |= z;
        }
        Self::from_packed(&xs, &zs, num_qubits, PauliPhase::Positive)
    }

    /// Builds a string from (Pauli, qubit indices) groups.
    ///
    /// ```
    /// let p = stim::PauliString::from_pauli_groups([('X', [0, 3]), ('Z', [1, 4])]).unwrap();
    /// assert_eq!(p.to_string(), "+XZ_XZ");
    /// ```
    pub fn from_pauli_groups<P: Into<PauliValue>, I: IntoIterator<Item = usize>>(
        groups: impl IntoIterator<Item = (P, I)>,
    ) -> crate::Result<Self> {
        Self::from_indexed_paulis(groups.into_iter().flat_map(|(pauli, indices)| {
            let pauli = pauli.into();
            indices.into_iter().map(move |index| (index, pauli))
        }))
    }

    /// Returns a random Pauli string of the requested length.
    ///
    /// # Examples
    ///
    /// ```
    /// let p = stim::PauliString::random(4);
    /// assert_eq!(p.num_qubits(), 4);
    /// ```
    #[must_use]
    pub fn random(num_qubits: usize) -> Self {
        Self::try_random(num_qubits).expect("cannot sample a random Pauli string")
    }

    /// Samples a real Pauli string, reporting invalid dimensions or a seed error.
    pub fn try_random(num_qubits: usize) -> crate::Result<Self> {
        Ok(Self::from_real(stim_cxx::PauliString::try_random(
            num_qubits,
        )?))
    }

    /// Samples uniformly from the Paulis, allowing all four phases when enabled.
    #[must_use]
    pub fn random_with_imaginary(num_qubits: usize, allow_imaginary: bool) -> Self {
        Self::try_random_with_imaginary(num_qubits, allow_imaginary)
            .expect("cannot sample a random Pauli string")
    }

    /// Samples with optional imaginary phases and checked dimensions.
    pub fn try_random_with_imaginary(
        num_qubits: usize,
        allow_imaginary: bool,
    ) -> crate::Result<Self> {
        if !allow_imaginary {
            return Self::try_random(num_qubits);
        }
        let (inner, imag) = stim_cxx::PauliString::try_random_with_phase(num_qubits)?;
        Ok(Self { inner, imag })
    }

    /// Iterates over all Pauli strings matching the requested filters.
    ///
    /// # Examples
    ///
    /// ```
    /// let all: Vec<_> = stim::PauliString::iter_all(1, 0, 1, "XYZ").collect();
    /// assert_eq!(all.len(), 4);
    /// assert_eq!(all[0], "+_".parse::<stim::PauliString>().unwrap());
    /// ```
    #[must_use]
    pub fn iter_all(
        num_qubits: usize,
        min_weight: usize,
        max_weight: usize,
        allowed_paulis: &str,
    ) -> crate::PauliStringIterator {
        Self::try_iter_all(num_qubits, min_weight, max_weight, allowed_paulis)
            .expect("invalid Pauli iterator arguments")
    }

    /// Iterates over the requested weights. Only uppercase X, Y and Z are allowed.
    pub fn try_iter_all(
        num_qubits: usize,
        min_weight: usize,
        max_weight: usize,
        allowed_paulis: &str,
    ) -> crate::Result<crate::PauliStringIterator> {
        if !allowed_paulis
            .bytes()
            .all(|p| matches!(p, b'X' | b'Y' | b'Z'))
        {
            return Err(crate::StimError::new(
                "allowed_paulis may only contain X, Y, and Z",
            ));
        }
        Ok(crate::PauliStringIterator {
            inner: stim_cxx::PauliString::try_iter_all(
                num_qubits,
                min_weight,
                max_weight,
                allowed_paulis.contains('X'),
                allowed_paulis.contains('Y'),
                allowed_paulis.contains('Z'),
            )?,
        })
    }

    /// Returns the number of qubits described by the Pauli string.
    #[must_use]
    pub fn num_qubits(&self) -> usize {
        self.inner.num_qubits()
    }

    /// Returns the number of qubits described by the Pauli string.
    #[must_use]
    pub fn len(&self) -> usize {
        self.num_qubits()
    }

    /// Returns whether the Pauli string is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the number of non-identity Paulis.
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!("+_XYZ".parse::<stim::PauliString>().unwrap().weight(), 3);
    /// ```
    #[must_use]
    pub fn weight(&self) -> usize {
        self.inner.weight()
    }

    /// Borrows the packed X and Z bits without allocating. Qubit zero
    /// is the low bit of byte zero. Use [`Self::phase`] for the global phase.
    #[must_use]
    pub fn as_packed_bits(&self) -> (&[u8], &[u8]) {
        self.inner.packed_bits()
    }

    /// Exports the Pauli string as unpacked X/Z indicator vectors.
    ///
    /// # Examples
    ///
    /// ```
    /// let p = "_XYZ".parse::<stim::PauliString>().unwrap();
    /// let (xs, zs) = p.to_ndarray();
    /// assert_eq!(xs, ndarray::array![false, true, true, false]);
    /// assert_eq!(zs, ndarray::array![false, false, true, true]);
    /// ```
    #[must_use]
    pub fn to_ndarray(&self) -> (Array1<bool>, Array1<bool>) {
        let (xs, zs) = self.as_packed_bits();
        let len = self.len();
        (
            crate::unpack_bits(xs, len).into(),
            crate::unpack_bits(zs, len).into(),
        )
    }

    /// Exports the Pauli string as bit-packed X/Z indicator vectors.
    ///
    /// # Examples
    ///
    /// ```
    /// let p = "_XYZ___XYXZYZ".parse::<stim::PauliString>().unwrap();
    /// let (xs, zs) = p.to_ndarray_bit_packed();
    /// assert_eq!(xs, ndarray::array![0x86, 0x0B]);
    /// assert_eq!(zs, ndarray::array![0x0C, 0x1D]);
    /// ```
    #[must_use]
    pub fn to_ndarray_bit_packed(&self) -> (Array1<u8>, Array1<u8>) {
        let (xs, zs) = self.as_packed_bits();
        (Array1::from(xs.to_vec()), Array1::from(zs.to_vec()))
    }

    /// Builds a Pauli string from unpacked X/Z indicator vectors.
    ///
    /// # Examples
    ///
    /// ```
    /// let p = stim::PauliString::from_ndarray(
    ///     ndarray::array![false, true, true, false].view(),
    ///     ndarray::array![false, false, true, true].view(),
    ///     -1,
    /// )
    /// .unwrap();
    /// assert_eq!(p, "-_XYZ".parse::<stim::PauliString>().unwrap());
    /// ```
    pub fn from_ndarray(
        xs: ArrayView1<'_, bool>,
        zs: ArrayView1<'_, bool>,
        sign: i32,
    ) -> crate::Result<Self> {
        Self::from_ndarray_with_phase(xs, zs, PauliPhase::from_real_sign(sign)?)
    }

    /// Builds a Pauli string with any unit phase from X/Z indicator vectors.
    pub fn from_ndarray_with_phase(
        xs: ArrayView1<'_, bool>,
        zs: ArrayView1<'_, bool>,
        phase: PauliPhase,
    ) -> crate::Result<Self> {
        if xs.len() != zs.len() {
            return Err(crate::StimError::new("Inconsistent xs/zs lengths"));
        }
        let pack = |bits: ArrayView1<'_, bool>| crate::pack_bits(&contiguous_slice(bits));
        Self::from_packed(&pack(xs), &pack(zs), xs.len(), phase)
    }

    /// Builds a Pauli string from bit-packed X/Z indicator vectors.
    ///
    /// # Examples
    ///
    /// ```
    /// let p = stim::PauliString::from_ndarray_bit_packed(
    ///     ndarray::array![0x86, 0x0B].view(),
    ///     ndarray::array![0x0C, 0x1D].view(),
    ///     13,
    ///     1,
    /// )
    /// .unwrap();
    /// assert_eq!(p, "+_XYZ___XYXZYZ".parse::<stim::PauliString>().unwrap());
    /// ```
    pub fn from_ndarray_bit_packed(
        xs: ArrayView1<'_, u8>,
        zs: ArrayView1<'_, u8>,
        num_qubits: usize,
        sign: i32,
    ) -> crate::Result<Self> {
        Self::from_ndarray_bit_packed_with_phase(
            xs,
            zs,
            num_qubits,
            PauliPhase::from_real_sign(sign)?,
        )
    }

    /// Builds a Pauli string with any unit phase from little-endian packed X/Z bits.
    /// Each array must have exactly `num_qubits.div_ceil(8)` bytes. High padding bits are ignored.
    pub fn from_ndarray_bit_packed_with_phase(
        xs: ArrayView1<'_, u8>,
        zs: ArrayView1<'_, u8>,
        num_qubits: usize,
        phase: PauliPhase,
    ) -> crate::Result<Self> {
        Self::from_packed(
            &contiguous_slice(xs),
            &contiguous_slice(zs),
            num_qubits,
            phase,
        )
    }

    fn from_packed(
        xs: &[u8],
        zs: &[u8],
        num_qubits: usize,
        phase: PauliPhase,
    ) -> crate::Result<Self> {
        Ok(Self {
            inner: stim_cxx::PauliString::from_packed(xs, zs, num_qubits, phase.is_negative())?,
            imag: phase.is_imaginary(),
        })
    }

    /// Converts the Pauli string into a unitary matrix.
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!(
    ///     "-YZ".parse::<stim::PauliString>()
    ///         .unwrap()
    ///         .to_unitary_matrix(stim::Endian::Little)
    ///         .unwrap()[0][1],
    ///     stim::Complex32::new(0.0, 1.0)
    /// );
    /// ```
    pub fn to_unitary_matrix(
        &self,
        endian: crate::Endian,
    ) -> crate::Result<Vec<Vec<crate::Complex32>>> {
        let q = self.len();
        // The matrix has 4^q complex entries. Reject unrepresentable sizes before allocating.
        if q >= usize::BITS as usize / 2
            || (1usize << (2 * q)) > isize::MAX as usize / size_of::<crate::Complex32>()
        {
            return Err(crate::StimError::new("Too many qubits."));
        }
        let read_mask = |bytes: &[u8]| {
            let mut mask = [0; size_of::<usize>()];
            mask[..bytes.len()].copy_from_slice(bytes);
            Self::ordered_mask(usize::from_le_bytes(mask), q, endian)
        };
        let (xs, zs) = self.as_packed_bits();
        let x_mask = read_mask(xs);
        let z_mask = read_mask(zs);
        let n = 1usize << q;
        let mut result = vec![vec![crate::Complex32::new(0.0, 0.0); n]; n];
        let mut start_phase = (x_mask & z_mask).count_ones() as u8;
        start_phase = start_phase.wrapping_add(self.phase_code());
        for (row_index, row) in result.iter_mut().enumerate() {
            let col = row_index ^ x_mask;
            let phase = start_phase.wrapping_add(((col & z_mask).count_ones() as u8) * 2);
            row[col] = Self::phase_from_code(phase).as_complex32();
        }
        Ok(result)
    }

    /// Returns the Pauli code at an index.
    ///
    /// Codes are `0=I`, `1=X`, `2=Y`, `3=Z`.
    ///
    /// # Examples
    ///
    /// ```
    /// let p = "+_XYZ".parse::<stim::PauliString>().unwrap();
    /// assert_eq!(p.get(1).unwrap(), 1);
    /// assert_eq!(p.get(-1).unwrap(), 3);
    /// ```
    pub fn get(&self, index: isize) -> crate::Result<u8> {
        let normalized = crate::normalize_index(index, self.len())
            .ok_or_else(|| crate::StimError::new(format!("index {index} out of range")))?;
        self.inner
            .get_item(normalized as i64)
            .map_err(crate::StimError::from)
    }

    /// Replaces the Pauli at an index.
    ///
    /// # Examples
    ///
    /// ```
    /// let mut p = "+_XYZ".parse::<stim::PauliString>().unwrap();
    /// p.set(0, 'Z').unwrap();
    /// p.set(-1, 1u8).unwrap();
    /// assert_eq!(p, "+ZXYX".parse::<stim::PauliString>().unwrap());
    /// ```
    pub fn set(&mut self, index: isize, new_pauli: impl Into<PauliValue>) -> crate::Result<()> {
        let normalized = crate::normalize_index(index, self.len())
            .ok_or_else(|| crate::StimError::new(format!("index {index} out of range")))?;
        let code = new_pauli.into().code().map_err(|_| {
            crate::StimError::new("Expected new_pauli in [0, 1, 2, 3, '_', 'I', 'X', 'Y', 'Z']")
        })?;
        self.inner
            .set_item(normalized as i64, code)
            .map_err(crate::StimError::from)
    }

    /// Returns a sliced Pauli string with positive phase.
    ///
    /// # Examples
    ///
    /// ```
    /// let p = "+_XYZ___XYXZYZ".parse::<stim::PauliString>().unwrap();
    /// assert_eq!(p.slice(None, Some(-1), 1).unwrap().to_string(), "+_XYZ___XYXZY");
    /// assert_eq!(p.slice(None, None, 2).unwrap().to_string(), "+_Y__YZZ");
    /// ```
    pub fn slice(
        &self,
        start: Option<isize>,
        stop: Option<isize>,
        step: isize,
    ) -> crate::Result<Self> {
        if step == 0 {
            return Err(crate::StimError::new("slice step cannot be zero"));
        }
        let (start, count) = crate::slice_bounds(self.len() as isize, start, stop, step);
        Ok(Self::from_real(self.inner.get_slice(
            start as i64,
            step as i64,
            count as i64,
        )))
    }

    /// Returns whether two Pauli strings commute.
    ///
    /// # Examples
    ///
    /// ```
    /// let x = "+X".parse::<stim::PauliString>().unwrap();
    /// let z = "+Z".parse::<stim::PauliString>().unwrap();
    /// assert!(!x.commutes(&z));
    /// assert!(x.commutes(&x));
    /// ```
    #[must_use]
    pub fn commutes(&self, other: &Self) -> bool {
        self.inner.commutes(&other.inner)
    }

    /// Returns indices whose Pauli appears in `included_paulis`.
    ///
    /// # Examples
    ///
    /// ```
    /// let p = "+_XYZ___XYXZYZ".parse::<stim::PauliString>().unwrap();
    /// assert_eq!(p.pauli_indices("XZ").unwrap(), vec![1, 3, 7, 9, 10, 12]);
    /// ```
    pub fn pauli_indices(&self, included_paulis: &str) -> crate::Result<Vec<usize>> {
        self.inner
            .pauli_indices(included_paulis)
            .map(|indices| indices.into_iter().map(|index| index as usize).collect())
            .map_err(crate::StimError::from)
    }

    /// Returns the real sign component (`±1`) of the Pauli string.
    #[must_use]
    pub fn sign(&self) -> i32 {
        self.inner.sign_code()
    }

    /// Returns the real sign component of the phase.
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!("-iX".parse::<stim::PauliString>().unwrap().real_sign(), -1);
    /// ```
    #[must_use]
    pub fn real_sign(&self) -> i32 {
        self.sign()
    }

    /// Returns the full unit phase carried by the Pauli string.
    ///
    /// # Examples
    ///
    /// ```
    /// let p = "iX".parse::<stim::PauliString>().unwrap();
    /// assert_eq!(p.phase(), stim::PauliPhase::PositiveImaginary);
    /// assert!(p.has_imaginary_phase());
    /// ```
    #[must_use]
    pub fn phase(&self) -> PauliPhase {
        Self::phase_from_code(self.phase_code())
    }

    /// Replaces the global phase without changing any qubit.
    pub fn set_phase(&mut self, phase: PauliPhase) {
        self.inner.set_sign(phase.is_negative());
        self.imag = phase.is_imaginary();
    }

    /// Returns the phase as a complex number.
    #[must_use]
    pub fn complex_phase(&self) -> crate::Complex32 {
        self.phase().as_complex32()
    }

    /// Returns whether the phase is imaginary (`±i`).
    #[must_use]
    pub fn has_imaginary_phase(&self) -> bool {
        self.imag
    }

    /// Returns a copy of the Pauli string.
    #[must_use]
    pub fn pos(&self) -> Self {
        self.clone()
    }

    /// Infers a Pauli string from a unitary matrix.
    ///
    /// # Examples
    ///
    /// ```
    /// let matrix = "-iX".parse::<stim::PauliString>()
    ///     .unwrap()
    ///     .to_unitary_matrix(stim::Endian::Little)
    ///     .unwrap();
    /// let p = stim::PauliString::from_unitary_matrix(&matrix, stim::Endian::Little, false).unwrap();
    /// assert_eq!(p, "-iX".parse::<stim::PauliString>().unwrap());
    /// ```
    pub fn from_unitary_matrix(
        matrix: &[Vec<crate::Complex32>],
        endian: crate::Endian,
        unsigned: bool,
    ) -> crate::Result<Self> {
        let n = matrix.len();
        if matrix.iter().any(|row| row.len() != n) {
            return Err(crate::StimError::new("matrix must be square"));
        }
        if !n.is_power_of_two() {
            return Err(crate::StimError::new(
                "The given unitary matrix isn't a Pauli string matrix. Its height isn't a power of 2.",
            ));
        }
        let invalid = |reason: &str| {
            crate::StimError::new(format!(
                "The given unitary matrix isn't a Pauli string matrix. {reason}"
            ))
        };
        let mut unphase = None;
        let mut x = 0;
        let mut z = 0;
        let mut first_phase = 0;
        for (row_index, row) in matrix.iter().enumerate() {
            let mut nonzero = None;
            for (column, &cell) in row.iter().enumerate() {
                if !cell.is_finite() {
                    return Err(invalid("It has non-finite entries."));
                }
                if cell.norm_sqr() < 1e-4 {
                    continue;
                }
                if nonzero.is_some() {
                    return Err(invalid("It has two non-zero entries in the same row."));
                }
                let value = if unsigned {
                    cell * *unphase.get_or_insert_with(|| cell.conj())
                } else {
                    cell
                };
                let phase = (0..4)
                    .find(|&code| {
                        (value - Self::phase_from_code(code).as_complex32()).norm_sqr() < 1e-4
                    })
                    .ok_or_else(|| {
                        invalid(if unsigned {
                            "It has values besides 0, 1, -1, 1j, and -1j (up to global phase)."
                        } else {
                            "It has values besides 0, 1, -1, 1j, and -1j."
                        })
                    })?;
                nonzero = Some((column, phase));
            }
            let (column, phase) =
                nonzero.ok_or_else(|| invalid("It has a row with no non-zero entries."))?;
            if row_index == 0 {
                x = column;
                first_phase = phase;
            }
            if row_index ^ column != x {
                return Err(invalid("Rows disagree about which qubits are flipped."));
            }
            // A single-bit row identifies that qubit's Z flag before any later row uses it.
            if row_index.is_power_of_two() && phase != first_phase {
                z |= row_index;
            }
            let sign_flip = (row_index & z).count_ones() as u8 & 1;
            if phase != first_phase ^ (sign_flip << 1) {
                return Err(invalid("It doesn't have consistent phase flips."));
            }
        }

        let phase = if unsigned {
            PauliPhase::Positive
        } else {
            Self::phase_from_code(first_phase + (x & z).count_ones() as u8)
        };
        let q = n.trailing_zeros() as usize;
        let bytes = q.div_ceil(8);
        Self::from_packed(
            &Self::ordered_mask(x, q, endian).to_le_bytes()[..bytes],
            &Self::ordered_mask(z, q, endian).to_le_bytes()[..bytes],
            q,
            phase,
        )
    }

    /// Divides the Pauli string by a unit complex phase.
    ///
    /// # Examples
    ///
    /// ```
    /// let p = "iX".parse::<stim::PauliString>().unwrap();
    /// assert_eq!(
    ///     p.div_complex_unit(stim::Complex32::new(0.0, 1.0)).unwrap(),
    ///     "+X".parse::<stim::PauliString>().unwrap()
    /// );
    /// ```
    pub fn div_complex_unit(&self, divisor: crate::Complex32) -> crate::Result<Self> {
        let divisor = Self::phase_from_code(Self::unit_phase_code(divisor)?);
        Ok(self.clone() / divisor)
    }

    /// Divides the Pauli string by a unit complex phase in place.
    pub fn div_assign_complex_unit(&mut self, divisor: crate::Complex32) -> crate::Result<()> {
        *self /= Self::phase_from_code(Self::unit_phase_code(divisor)?);
        Ok(())
    }

    /// Converts the Pauli string into a tableau.
    ///
    /// # Examples
    ///
    /// ```
    /// let p = "+X".parse::<stim::PauliString>().unwrap();
    /// let t = p.to_tableau();
    /// assert_eq!(t.to_pauli_string().unwrap(), p);
    /// ```
    #[must_use]
    pub fn to_tableau(&self) -> crate::Tableau {
        self.try_to_tableau()
            .expect("failed to convert Pauli string to tableau")
    }

    /// Converts this Pauli string to a tableau with checked dimensions.
    pub fn try_to_tableau(&self) -> crate::Result<crate::Tableau> {
        Ok(crate::Tableau {
            inner: self.inner.try_to_tableau()?,
        })
    }

    /// Conjugates the Pauli string by a tableau applied on the given targets.
    ///
    /// # Examples
    ///
    /// ```
    /// let p = "_XYZ".parse::<stim::PauliString>().unwrap();
    /// let cz = stim::Tableau::from_named_gate("CZ").unwrap();
    /// assert_eq!(
    ///     p.after_tableau(&cz, &[0, 1]).unwrap(),
    ///     "+ZXYZ".parse::<stim::PauliString>().unwrap()
    /// );
    /// ```
    pub fn after_tableau(
        &self,
        operation: &crate::Tableau,
        targets: &[usize],
    ) -> crate::Result<Self> {
        operation
            .inner
            .conjugate_pauli_string_within(&self.inner, targets, false)
            .map(|inner| Self {
                inner,
                imag: self.imag,
            })
            .map_err(crate::StimError::from)
    }

    /// Conjugates the Pauli string by a tableau before it acts on the given targets.
    pub fn before_tableau(
        &self,
        operation: &crate::Tableau,
        targets: &[usize],
    ) -> crate::Result<Self> {
        operation
            .inner
            .conjugate_pauli_string_within(&self.inner, targets, true)
            .map(|inner| Self {
                inner,
                imag: self.imag,
            })
            .map_err(crate::StimError::from)
    }

    /// Conjugates the Pauli string by a circuit.
    pub fn after_circuit(&self, operation: &crate::Circuit) -> crate::Result<Self> {
        Ok(Self {
            inner: self.inner.conjugate_circuit(&operation.inner, false)?,
            imag: self.imag,
        })
    }

    /// Conjugates the Pauli string by a circuit in reverse.
    pub fn before_circuit(&self, operation: &crate::Circuit) -> crate::Result<Self> {
        Ok(Self {
            inner: self.inner.conjugate_circuit(&operation.inner, true)?,
            imag: self.imag,
        })
    }

    /// Conjugates the Pauli string by a circuit instruction.
    pub fn after_instruction(&self, operation: &crate::CircuitInstruction) -> crate::Result<Self> {
        let mut circuit = crate::Circuit::new();
        circuit.append_instruction(operation)?;
        self.after_circuit(&circuit)
    }

    /// Conjugates the Pauli string by a circuit instruction in reverse.
    pub fn before_instruction(&self, operation: &crate::CircuitInstruction) -> crate::Result<Self> {
        let mut circuit = crate::Circuit::new();
        circuit.append_instruction(operation)?;
        self.before_circuit(&circuit)
    }

    /// Conjugates the Pauli string by any supported operation.
    ///
    /// # Examples
    ///
    /// ```
    /// let p = "_XYZ".parse::<stim::PauliString>().unwrap();
    /// let cz = stim::Tableau::from_named_gate("CZ").unwrap();
    /// assert_eq!(
    ///     p.after((&cz, &[0, 1][..])).unwrap(),
    ///     "+ZXYZ".parse::<stim::PauliString>().unwrap()
    /// );
    /// ```
    pub fn after<'a>(
        &self,
        operation: impl Into<PauliStringConjugation<'a>>,
    ) -> crate::Result<Self> {
        match operation.into() {
            PauliStringConjugation::Circuit(circuit) => self.after_circuit(circuit),
            PauliStringConjugation::Instruction(instruction) => self.after_instruction(instruction),
            PauliStringConjugation::Tableau { tableau, targets } => {
                self.after_tableau(tableau, targets)
            }
        }
    }

    /// Conjugates the Pauli string by any supported operation in reverse.
    pub fn before<'a>(
        &self,
        operation: impl Into<PauliStringConjugation<'a>>,
    ) -> crate::Result<Self> {
        match operation.into() {
            PauliStringConjugation::Circuit(circuit) => self.before_circuit(circuit),
            PauliStringConjugation::Instruction(instruction) => {
                self.before_instruction(instruction)
            }
            PauliStringConjugation::Tableau { tableau, targets } => {
                self.before_tableau(tableau, targets)
            }
        }
    }
}

impl Display for PauliString {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let text = self.inner.to_text();
        if self.imag {
            let (sign, body) = text.split_at(1);
            write!(f, "{sign}i{body}")
        } else {
            f.write_str(&text)
        }
    }
}

impl fmt::Debug for PauliString {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "stim.PauliString({:?})", self.to_string())
    }
}

impl FromStr for PauliString {
    type Err = crate::StimError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let (inner, imag) = stim_cxx::PauliString::from_flex_text(s.trim())?;
        Ok(Self { inner, imag })
    }
}

impl Add for PauliString {
    type Output = Self;

    fn add(mut self, rhs: Self) -> Self::Output {
        self += rhs;
        self
    }
}

impl AddAssign for PauliString {
    fn add_assign(&mut self, rhs: Self) {
        self.imag = self
            .inner
            .product_assign(self.imag, &rhs.inner, rhs.imag, true);
    }
}

impl Neg for PauliString {
    type Output = Self;

    fn neg(mut self) -> Self::Output {
        self.inner.set_sign(self.sign() > 0);
        self
    }
}

impl Mul for PauliString {
    type Output = Self;

    fn mul(mut self, rhs: Self) -> Self::Output {
        self *= rhs;
        self
    }
}

impl MulAssign for PauliString {
    fn mul_assign(&mut self, rhs: Self) {
        self.imag = self
            .inner
            .product_assign(self.imag, &rhs.inner, rhs.imag, false);
    }
}

impl Mul<PauliPhase> for PauliString {
    type Output = Self;

    fn mul(mut self, rhs: PauliPhase) -> Self {
        self *= rhs;
        self
    }
}

impl MulAssign<PauliPhase> for PauliString {
    fn mul_assign(&mut self, rhs: PauliPhase) {
        self.set_phase(Self::phase_from_code(
            self.phase_code().wrapping_add(rhs as u8),
        ));
    }
}

impl Mul<PauliString> for PauliPhase {
    type Output = PauliString;

    fn mul(self, rhs: PauliString) -> PauliString {
        rhs * self
    }
}

impl Div<PauliPhase> for PauliString {
    type Output = Self;

    fn div(mut self, rhs: PauliPhase) -> Self {
        self /= rhs;
        self
    }
}

impl DivAssign<PauliPhase> for PauliString {
    fn div_assign(&mut self, rhs: PauliPhase) {
        self.set_phase(Self::phase_from_code(
            self.phase_code().wrapping_sub(rhs as u8),
        ));
    }
}

impl Mul<u64> for PauliString {
    type Output = Self;

    fn mul(mut self, rhs: u64) -> Self::Output {
        self *= rhs;
        self
    }
}

impl MulAssign<u64> for PauliString {
    fn mul_assign(&mut self, rhs: u64) {
        let power = usize::try_from(rhs).expect("tensor power too large for this platform");
        self.imag = self.inner.repeat_assign(self.imag, power);
    }
}

impl Mul<PauliString> for u64 {
    type Output = PauliString;

    fn mul(self, rhs: PauliString) -> Self::Output {
        rhs * self
    }
}

#[cfg(test)]
mod tests {
    use super::{PauliPhase, PauliString};
    use std::str::FromStr;

    use crate::{Circuit, CircuitInstruction, Complex32, Tableau};

    #[test]
    fn sparse_products_and_empty_phases_match_stim() {
        for (text, expected) in [
            ("-", "-"),
            ("-i", "-i"),
            ("i", "+i"),
            ("X1*Y1*Z3", "+i_Z_Z"),
            ("-iX2*Y2", "+__Z"),
            ("x1*z1", "-i_Y"),
            ("I6", "+_______"),
        ] {
            let p: PauliString = text.parse().unwrap();
            assert_eq!(p.to_string(), expected);
            assert_eq!(
                p.slice(None, None, 1).unwrap().phase(),
                PauliPhase::Positive
            );
        }
        for invalid in ["X*", "Z0*X", "Q6", "Y16777216", "X18446744073709551614"] {
            assert!(invalid.parse::<PauliString>().is_err());
        }
    }

    #[test]
    fn ordered_pauli_products_and_tensor_powers_keep_all_four_phases() {
        for (left, right, expected) in [
            ("X", "Y", "+iZ"),
            ("Y", "X", "-iZ"),
            ("-iX", "-Y_", "-Z_"),
            ("XX", "Y", "+iZX"),
            ("X", "ZZZ", "-iYZZ"),
            ("i", "i", "-"),
            ("-iY", "-iY", "-_"),
        ] {
            let mut a: PauliString = left.parse().unwrap();
            let b: PauliString = right.parse().unwrap();
            assert_eq!((a.clone() * b.clone()).to_string(), expected);
            a *= b;
            assert_eq!(a.to_string(), expected);
        }
        let mut p: PauliString = "-iX".parse().unwrap();
        assert_eq!((p.clone() + p.clone()).to_string(), "-XX");
        for (power, expected) in [(0u64, "+"), (2, "-XX"), (3, "+iXXX")] {
            assert_eq!((p.clone() * power).to_string(), expected);
        }
        assert_eq!(
            (PauliPhase::PositiveImaginary * p.clone()).to_string(),
            "+X"
        );
        for phase in [
            PauliPhase::Positive,
            PauliPhase::PositiveImaginary,
            PauliPhase::Negative,
            PauliPhase::NegativeImaginary,
        ] {
            let original = p.clone();
            p *= phase;
            assert_eq!(
                p.complex_phase(),
                original.complex_phase() * phase.as_complex32()
            );
            p /= phase;
            assert_eq!(p, original);
            p.set_phase(phase);
            assert_eq!(p.phase(), phase);
        }
        assert!(
            p.div_assign_complex_unit(Complex32::new(f32::NAN, 0.0))
                .is_err()
        );
        assert_eq!(p.to_string(), "-iX");
    }

    #[test]
    fn dense_and_sparse_constructors_validate_conflicts_and_indices() {
        let expected = PauliString::from_paulis([1u8, 0, 2, 3, 0]).unwrap();
        assert_eq!(expected.to_string(), "+X_YZ_");
        let indexed = std::collections::BTreeMap::from([(3, 'Z'), (0, 'x'), (2, 'y'), (4, 'I')]);
        assert_eq!(PauliString::from_indexed_paulis(indexed).unwrap(), expected);
        let groups = [
            ('X', vec![0, 0]),
            ('I', vec![0, 4]),
            ('Z', vec![3]),
            ('Y', vec![2]),
        ];
        assert_eq!(PauliString::from_pauli_groups(groups).unwrap(), expected);
        assert!(PauliString::from_pauli_groups([('X', [4]), ('Y', [4])]).is_err());
        assert!(PauliString::from_indexed_paulis([(usize::MAX, 'X')]).is_err());
        assert!(PauliString::from_paulis([4u8]).is_err());
        assert_eq!(
            PauliString::from_paulis(Vec::<char>::new()).unwrap().len(),
            0
        );
    }

    #[test]
    fn bit_arrays_handle_strides_padding_and_simd_boundaries() {
        let xs = ndarray::array![0xffu8, 0, 1];
        let zs = ndarray::array![0u8, 1, 0];
        let p = PauliString::from_ndarray_bit_packed_with_phase(
            xs.slice(ndarray::s![..;-2]),
            zs.slice(ndarray::s![..;2]),
            9,
            PauliPhase::NegativeImaginary,
        )
        .unwrap();
        assert_eq!(p.to_string(), "-iX_______X");
        assert_eq!(p.weight(), 2);
        assert_eq!(p.as_packed_bits(), (&[1, 1][..], &[0, 0][..]));
        assert_eq!(p.to_ndarray_bit_packed().0, ndarray::array![1, 1]);
        for n in [0, 1, 7, 8, 9, 63, 64, 65, 127, 128, 129, 255, 256, 257] {
            let p = PauliString::from_paulis("IXYZ".chars().cycle().take(n)).unwrap()
                * PauliPhase::PositiveImaginary;
            let (xs, zs) = p.to_ndarray_bit_packed();
            assert_eq!(
                PauliString::from_ndarray_bit_packed_with_phase(
                    xs.view(),
                    zs.view(),
                    p.len(),
                    p.phase()
                )
                .unwrap(),
                p
            );
            let (xs, zs) = p.to_ndarray();
            let reversed = PauliString::from_ndarray_with_phase(
                xs.slice(ndarray::s![..;-1]),
                zs.slice(ndarray::s![..;-1]),
                p.phase(),
            )
            .unwrap();
            assert_eq!(reversed, p.slice(None, None, -1).unwrap() * p.phase());
        }
    }

    #[test]
    fn circuit_conjugation_supports_compatible_measurements() {
        let p: PauliString = "iZ".parse().unwrap();
        let m: Circuit = "M 0".parse().unwrap();
        assert_eq!(p.after(&m).unwrap(), p);
        assert_eq!(p.before(&m).unwrap(), p);
        assert!("X".parse::<PauliString>().unwrap().after(&m).is_err());
        assert!(p.before(&"H 1".parse::<Circuit>().unwrap()).is_err());
        assert_eq!(
            p.before(&"R 0".parse::<Circuit>().unwrap())
                .unwrap()
                .to_string(),
            "+i_"
        );
    }

    #[test]
    fn matrix_masks_round_trip_endianness_and_reject_impossible_sizes() {
        for endian in [crate::Endian::Little, crate::Endian::Big] {
            for text in ["-i", "iY", "X_ZY", "-iYZX_Y"] {
                let p: PauliString = text.parse().unwrap();
                let matrix = p.to_unitary_matrix(endian).unwrap();
                assert_eq!(
                    PauliString::from_unitary_matrix(&matrix, endian, false).unwrap(),
                    p
                );
            }
            assert!(PauliString::new(32).to_unitary_matrix(endian).is_err());
        }
    }

    #[test]
    fn pauli_string_numpy_style_bit_conversions_match_documented_examples() {
        let p = "_XYZ___XYXZYZ".parse::<PauliString>().unwrap();

        let (xs, zs) = p.to_ndarray();
        assert_eq!(
            xs,
            ndarray::array![
                false, true, true, false, false, false, false, true, true, true, false, true,
                false,
            ]
        );
        assert_eq!(
            zs,
            ndarray::array![
                false, false, true, true, false, false, false, false, true, false, true, true,
                true,
            ]
        );

        let (xs_packed, zs_packed) = p.to_ndarray_bit_packed();
        assert_eq!(xs_packed, ndarray::array![0x86, 0x0B]);
        assert_eq!(zs_packed, ndarray::array![0x0C, 0x1D]);

        assert_eq!(
            PauliString::from_ndarray(xs.view(), zs.view(), -1).unwrap(),
            "-_XYZ___XYXZYZ".parse::<PauliString>().unwrap()
        );
        assert_eq!(
            PauliString::from_ndarray_bit_packed(xs_packed.view(), zs_packed.view(), 13, 1)
                .unwrap(),
            p
        );
    }

    #[test]
    fn pauli_string_numpy_style_round_trips_and_validates_lengths() {
        for text in ["", "X", "-XYZ", "+_XYZ___XYXZYZ"] {
            let p = text.parse::<PauliString>().unwrap();
            let (xs, zs) = p.to_ndarray();
            assert_eq!(
                PauliString::from_ndarray(xs.view(), zs.view(), p.sign()).unwrap(),
                p
            );

            let (xs_packed, zs_packed) = p.to_ndarray_bit_packed();
            assert_eq!(
                PauliString::from_ndarray_bit_packed(
                    xs_packed.view(),
                    zs_packed.view(),
                    p.len(),
                    p.sign(),
                )
                .unwrap(),
                p
            );
        }

        let err = PauliString::from_ndarray(
            ndarray::array![true, false].view(),
            ndarray::array![true].view(),
            1,
        )
        .unwrap_err();
        assert!(err.message().contains("Inconsistent xs/zs lengths"));

        let err = PauliString::from_ndarray_bit_packed(
            ndarray::array![0x86].view(),
            ndarray::array![0x0C, 0x1D].view(),
            13,
            1,
        )
        .unwrap_err();
        assert!(
            err.message()
                .contains("bit-packed arrays must each have length")
        );

        let err = PauliString::from_ndarray(
            ndarray::array![true].view(),
            ndarray::array![false].view(),
            0,
        )
        .unwrap_err();
        assert!(err.message().contains("sign must be +1 or -1"));
    }

    #[test]
    fn pauli_string_to_unitary_matrix_matches_documented_real_sign_examples() {
        assert_eq!(
            "-YZ"
                .parse::<PauliString>()
                .unwrap()
                .to_unitary_matrix(crate::Endian::Little)
                .unwrap(),
            vec![
                vec![
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 1.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                ],
                vec![
                    Complex32::new(0.0, -1.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                ],
                vec![
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, -1.0),
                ],
                vec![
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 1.0),
                    Complex32::new(0.0, 0.0),
                ],
            ]
        );

        assert_eq!(
            "ZYX"
                .parse::<PauliString>()
                .unwrap()
                .to_unitary_matrix(crate::Endian::Big)
                .unwrap(),
            vec![
                vec![
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, -1.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                ],
                vec![
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, -1.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                ],
                vec![
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 1.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                ],
                vec![
                    Complex32::new(0.0, 1.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                ],
                vec![
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 1.0),
                ],
                vec![
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 1.0),
                    Complex32::new(0.0, 0.0),
                ],
                vec![
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, -1.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                ],
                vec![
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, -1.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                ],
            ]
        );
    }

    #[test]
    fn pauli_string_to_unitary_matrix_reports_documented_error_shapes() {
        assert!("middle".parse::<crate::Endian>().is_err());
    }

    #[test]
    fn pauli_string_len_matches_documented_examples() {
        assert_eq!("XY_ZZ".parse::<PauliString>().unwrap().len(), 5);
        assert_eq!(
            format!("X{}Z", "_".repeat(98))
                .parse::<PauliString>()
                .unwrap()
                .len(),
            100
        );
    }

    #[test]
    fn pauli_string_weight_matches_documented_examples() {
        assert_eq!("+___".parse::<PauliString>().unwrap().weight(), 0);
        assert_eq!("+__X".parse::<PauliString>().unwrap().weight(), 1);
        assert_eq!("+XYZ".parse::<PauliString>().unwrap().weight(), 3);
        assert_eq!("-XXX___XXYZ".parse::<PauliString>().unwrap().weight(), 7);
    }

    #[test]
    fn pauli_string_after_matches_documented_examples() {
        let p = "_XYZ".parse::<PauliString>().unwrap();
        let cz = Tableau::from_named_gate("CZ").unwrap();

        assert_eq!(
            p.after_instruction(&CircuitInstruction::from_str("H 1").unwrap())
                .unwrap(),
            "+_ZYZ".parse::<PauliString>().unwrap()
        );
        assert_eq!(
            p.after_circuit(&Circuit::from_str("C_XYZ 1 2 3").unwrap())
                .unwrap(),
            "+_YZX".parse::<PauliString>().unwrap()
        );
        assert_eq!(
            p.after_tableau(&cz, &[0, 1]).unwrap(),
            "+ZXYZ".parse::<PauliString>().unwrap()
        );
        assert_eq!(
            p.after((&cz, &[0, 1][..])).unwrap(),
            "+ZXYZ".parse::<PauliString>().unwrap()
        );
    }

    #[test]
    fn pauli_string_before_matches_documented_examples() {
        let p = "_XYZ".parse::<PauliString>().unwrap();
        let cz = Tableau::from_named_gate("CZ").unwrap();

        assert_eq!(
            p.before_instruction(&CircuitInstruction::from_str("H 1").unwrap())
                .unwrap(),
            "+_ZYZ".parse::<PauliString>().unwrap()
        );
        assert_eq!(
            p.before_circuit(&Circuit::from_str("C_XYZ 1 2 3").unwrap())
                .unwrap(),
            "+_ZXY".parse::<PauliString>().unwrap()
        );
        assert_eq!(
            p.before_tableau(&cz, &[0, 1]).unwrap(),
            "+ZXYZ".parse::<PauliString>().unwrap()
        );
        assert_eq!(
            p.before((&cz, &[0, 1][..])).unwrap(),
            "+ZXYZ".parse::<PauliString>().unwrap()
        );
    }

    #[test]
    fn pauli_string_new_matches_documented_identity_behavior() {
        assert_eq!(PauliString::new(0).to_string(), "+");
        assert_eq!(PauliString::new(5).to_string(), "+_____");
    }

    #[test]
    fn pauli_string_copy_matches_documented_behavior() {
        let p1 = PauliString::random(2);
        let p2 = p1.clone();

        assert_eq!(p2, p1);
        assert_ne!((&p2 as *const PauliString), (&p1 as *const PauliString));
    }

    #[test]
    fn pauli_string_get_matches_documented_examples() {
        let p = "_XYZ".parse::<PauliString>().unwrap();

        assert_eq!(p.get(2).unwrap(), 2);
        assert_eq!(p.get(-1).unwrap(), 3);
    }

    #[test]
    fn pauli_string_slice_matches_documented_examples() {
        let p = "_XYZ".parse::<PauliString>().unwrap();

        assert_eq!(
            p.slice(None, Some(2), 1).unwrap(),
            "+_X".parse::<PauliString>().unwrap()
        );
        assert_eq!(
            p.slice(None, None, -1).unwrap(),
            "+ZYX_".parse::<PauliString>().unwrap()
        );
    }

    #[test]
    fn pauli_string_indexing_rejects_out_of_range_and_zero_step() {
        let p = "_XYZ".parse::<PauliString>().unwrap();

        assert!(p.get(4).unwrap_err().to_string().contains("out of range"));
        assert!(p.get(-5).unwrap_err().to_string().contains("out of range"));
        assert!(
            p.slice(None, None, 0)
                .unwrap_err()
                .to_string()
                .contains("step cannot be zero")
        );
    }

    #[test]
    fn pauli_string_iter_all_matches_documented_example_and_reiteration() {
        let iter = PauliString::iter_all(3, 1, 2, "XZ");
        let values: Vec<String> = iter.clone().map(|p| p.to_string()).collect();

        assert_eq!(
            values,
            vec![
                "+X__", "+Z__", "+_X_", "+_Z_", "+__X", "+__Z", "+XX_", "+XZ_", "+ZX_", "+ZZ_",
                "+X_X", "+X_Z", "+Z_X", "+Z_Z", "+_XX", "+_XZ", "+_ZX", "+_ZZ",
            ]
        );
        assert_eq!(iter.count(), 18);
    }

    #[test]
    fn pauli_string_tensor_power_matches_real_sign_examples() {
        assert_eq!(
            "X".parse::<PauliString>().unwrap() * 1_u64,
            "+X".parse::<PauliString>().unwrap()
        );
        assert_eq!(
            "X".parse::<PauliString>().unwrap() * 2_u64,
            "+XX".parse::<PauliString>().unwrap()
        );
        assert_eq!(
            "-X".parse::<PauliString>().unwrap() * 2_u64,
            "+XX".parse::<PauliString>().unwrap()
        );
        assert_eq!(
            "X".parse::<PauliString>().unwrap() * 3_u64,
            "+XXX".parse::<PauliString>().unwrap()
        );
    }

    #[test]
    fn pauli_string_tensor_power_assign_preserves_alias_identity() {
        let mut p = "-X".parse::<PauliString>().unwrap();
        let alias = &mut p as *mut PauliString;
        p *= 3_u64;
        assert_eq!(p, "-XXX".parse::<PauliString>().unwrap());
        assert_eq!(alias, &mut p as *mut PauliString);
    }

    #[test]
    fn pauli_string_left_tensor_power_matches_documented_real_sign_examples() {
        assert_eq!(
            2_u64 * "X".parse::<PauliString>().unwrap(),
            "+XX".parse::<PauliString>().unwrap()
        );
        assert_eq!(
            2_u64 * "-X".parse::<PauliString>().unwrap(),
            "+XX".parse::<PauliString>().unwrap()
        );
        assert_eq!(
            3_u64 * "X".parse::<PauliString>().unwrap(),
            "+XXX".parse::<PauliString>().unwrap()
        );
    }

    #[test]
    fn pauli_string_pos_and_set_match_documented_examples() {
        assert_eq!(
            "+X".parse::<PauliString>().unwrap().pos(),
            "+X".parse::<PauliString>().unwrap()
        );
        assert_eq!(
            "-YY".parse::<PauliString>().unwrap().pos(),
            "-YY".parse::<PauliString>().unwrap()
        );
        assert_eq!(
            "iZZZ".parse::<PauliString>().unwrap().pos(),
            "+iZZZ".parse::<PauliString>().unwrap()
        );

        let mut p = PauliString::new(4);
        p.set(2, 1u8).unwrap();
        assert_eq!(p.to_string(), "+__X_");
        p.set(0, 3u8).unwrap();
        p.set(1, 2u8).unwrap();
        p.set(3, 0u8).unwrap();
        assert_eq!(p.to_string(), "+ZYX_");
        p.set(0, 'I').unwrap();
        p.set(1, 'X').unwrap();
        p.set(2, 'Y').unwrap();
        p.set(3, 'Z').unwrap();
        assert_eq!(p.to_string(), "+_XYZ");
        p.set(-1, 'Y').unwrap();
        assert_eq!(p.to_string(), "+_XYY");

        let err = p.set(0, 4u8).unwrap_err();
        assert!(
            err.message()
                .contains("Expected new_pauli in [0, 1, 2, 3, '_', 'I', 'X', 'Y', 'Z']")
        );
    }

    #[test]
    fn pauli_string_commutes_matches_documented_examples() {
        let xx = "XX".parse::<PauliString>().unwrap();

        assert!(xx.commutes(&"X_".parse::<PauliString>().unwrap()));
        assert!(xx.commutes(&"XX".parse::<PauliString>().unwrap()));
        assert!(!xx.commutes(&"XY".parse::<PauliString>().unwrap()));
        assert!(!xx.commutes(&"XZ".parse::<PauliString>().unwrap()));
        assert!(xx.commutes(&"ZZ".parse::<PauliString>().unwrap()));
        assert!(xx.commutes(&"X_Y__".parse::<PauliString>().unwrap()));
        assert!(xx.commutes(&"".parse::<PauliString>().unwrap()));
    }

    #[test]
    fn pauli_string_pauli_indices_matches_documented_examples() {
        let ps = "_____X___Y____Z___".parse::<PauliString>().unwrap();

        assert_eq!(ps.pauli_indices("XYZ").unwrap(), vec![5, 9, 14]);
        assert_eq!(ps.pauli_indices("XZ").unwrap(), vec![5, 14]);
        assert_eq!(ps.pauli_indices("X").unwrap(), vec![5]);
        assert_eq!(ps.pauli_indices("Y").unwrap(), vec![9]);
        assert_eq!(
            ps.pauli_indices("IY").unwrap(),
            vec![0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17]
        );
        assert_eq!(
            format!(
                "-{}",
                (0..104)
                    .map(|k| match k {
                        100 => 'Y',
                        103 => 'X',
                        _ => '_',
                    })
                    .collect::<String>()
            )
            .parse::<PauliString>()
            .unwrap()
            .pauli_indices("XYZ")
            .unwrap(),
            vec![100, 103]
        );
    }

    #[test]
    fn pauli_string_pauli_indices_support_case_insensitive_filters_and_reject_invalid_chars() {
        let ps = "_XYZ".parse::<PauliString>().unwrap();

        assert_eq!(ps.pauli_indices("x").unwrap(), vec![1]);
        assert_eq!(ps.pauli_indices("y").unwrap(), vec![2]);
        assert_eq!(ps.pauli_indices("z").unwrap(), vec![3]);
        assert_eq!(ps.pauli_indices("I").unwrap(), vec![0]);
        assert_eq!(ps.pauli_indices("_").unwrap(), vec![0]);

        let err = ps.pauli_indices("k").unwrap_err();
        assert!(err.to_string().contains("Invalid character"));
    }

    #[test]
    fn pauli_string_random_matches_documented_basic_contract() {
        let p = PauliString::random(5);
        assert_eq!(p.len(), 5);
        assert!(matches!(p.sign(), -1 | 1));

        let p0 = PauliString::random(0);
        assert_eq!(p0.len(), 0);
        assert!(matches!(p0.sign(), -1 | 1));
        assert!(!PauliString::random_with_imaginary(4, false).has_imaginary_phase());
        assert_eq!(PauliString::random_with_imaginary(4, true).len(), 4);
    }

    #[test]
    fn pauli_string_phase_accessors_match_sign_model() {
        let p = "+X".parse::<PauliString>().unwrap();
        assert_eq!(p.phase(), PauliPhase::Positive);
        assert_eq!(p.real_sign(), 1);
        assert_eq!(p.complex_phase(), crate::Complex32::new(1.0, 0.0));
        assert!(!p.has_imaginary_phase());

        let p = "-X".parse::<PauliString>().unwrap();
        assert_eq!(p.phase(), PauliPhase::Negative);
        assert_eq!(p.real_sign(), -1);
        assert_eq!(p.complex_phase(), crate::Complex32::new(-1.0, 0.0));
        assert!(!p.has_imaginary_phase());

        let p = "iX".parse::<PauliString>().unwrap();
        assert_eq!(p.phase(), PauliPhase::PositiveImaginary);
        assert_eq!(p.real_sign(), 1);
        assert_eq!(p.complex_phase(), crate::Complex32::new(0.0, 1.0));
        assert!(p.has_imaginary_phase());

        let p = "-iX".parse::<PauliString>().unwrap();
        assert_eq!(p.phase(), PauliPhase::NegativeImaginary);
        assert_eq!(p.real_sign(), -1);
        assert_eq!(p.complex_phase(), crate::Complex32::new(0.0, -1.0));
        assert!(p.has_imaginary_phase());
    }

    #[test]
    fn pauli_string_add_and_add_assign_match_real_sign_tensor_product_examples() {
        assert_eq!(
            "X".parse::<PauliString>().unwrap() + "YZ".parse::<PauliString>().unwrap(),
            "+XYZ".parse::<PauliString>().unwrap()
        );

        let mut p = "-X".parse::<PauliString>().unwrap();
        let alias = &mut p as *mut PauliString;
        p += "YY".parse::<PauliString>().unwrap();
        assert_eq!(p, "-XYY".parse::<PauliString>().unwrap());
        assert_eq!(alias, &mut p as *mut PauliString);
    }

    #[test]
    fn pauli_string_neg_matches_real_sign_examples() {
        assert_eq!(
            -"X".parse::<PauliString>().unwrap(),
            "-X".parse::<PauliString>().unwrap()
        );
        assert_eq!(
            -"-Y".parse::<PauliString>().unwrap(),
            "+Y".parse::<PauliString>().unwrap()
        );
        assert_eq!(
            -"iZZZ".parse::<PauliString>().unwrap(),
            "-iZZZ".parse::<PauliString>().unwrap()
        );
    }

    #[test]
    fn pauli_string_complex_unit_division_matches_documented_examples() {
        let p = "X"
            .parse::<PauliString>()
            .unwrap()
            .div_complex_unit(crate::Complex32::new(0.0, 1.0))
            .unwrap();
        assert_eq!(p, "-iX".parse::<PauliString>().unwrap());

        let mut p = "X".parse::<PauliString>().unwrap();
        p.div_assign_complex_unit(crate::Complex32::new(0.0, 1.0))
            .unwrap();
        assert_eq!(p, "-iX".parse::<PauliString>().unwrap());
    }

    #[test]
    fn pauli_string_remaining_public_entrypoints_and_error_paths_are_exercised() {
        let empty = "".parse::<PauliString>().unwrap();
        assert!(empty.is_empty());
        assert!(PauliString::from_unitary_matrix(&[], crate::Endian::Little, false).is_err());
        for unsigned in [true, false] {
            for invalid in [f32::NAN, f32::INFINITY] {
                let mut matrix = PauliString::new(1)
                    .to_unitary_matrix(crate::Endian::Little)
                    .unwrap();
                matrix[1][0] = Complex32::new(invalid, 0.0);
                assert!(
                    PauliString::from_unitary_matrix(&matrix, crate::Endian::Little, unsigned)
                        .is_err()
                );
            }
        }
        assert_eq!(
            PauliString::from_unitary_matrix(
                &[vec![Complex32::new(1.0, 0.0)]],
                crate::Endian::Little,
                false
            )
            .unwrap(),
            empty
        );

        let mut p = PauliString::new(2);
        let invalid_code = p.set(0, 9u8).unwrap_err();
        assert!(invalid_code.to_string().contains("Expected new_pauli"));
        let invalid_symbol = p.set(0, 'Q').unwrap_err();
        assert!(invalid_symbol.to_string().contains("Expected new_pauli"));
        let invalid_sign = PauliString::from_ndarray_bit_packed(
            ndarray::array![0u8].view(),
            ndarray::array![0u8].view(),
            1,
            0,
        )
        .unwrap_err();
        assert!(invalid_sign.to_string().contains("sign must be +1 or -1"));

        let too_wide = PauliString::new(usize::BITS as usize)
            .to_unitary_matrix(crate::Endian::Little)
            .unwrap_err();
        assert!(too_wide.to_string().contains("Too many qubits"));

        assert_eq!(
            "-X".parse::<PauliString>()
                .unwrap()
                .to_unitary_matrix(crate::Endian::Little)
                .unwrap()[0][1],
            Complex32::new(-1.0, 0.0)
        );
        assert_eq!(
            "-iX"
                .parse::<PauliString>()
                .unwrap()
                .to_unitary_matrix(crate::Endian::Little)
                .unwrap()[0][1],
            Complex32::new(0.0, -1.0)
        );
        assert_eq!(
            PauliString::from_unitary_matrix(
                &"+XZ"
                    .parse::<PauliString>()
                    .unwrap()
                    .to_unitary_matrix(crate::Endian::Big)
                    .unwrap(),
                crate::Endian::Big,
                false,
            )
            .unwrap(),
            "+XZ".parse::<PauliString>().unwrap()
        );

        assert_eq!(
            "iX".parse::<PauliString>()
                .unwrap()
                .div_complex_unit(Complex32::new(1.0, 0.0))
                .unwrap(),
            "iX".parse::<PauliString>().unwrap()
        );
        assert_eq!(
            "iX".parse::<PauliString>()
                .unwrap()
                .div_complex_unit(Complex32::new(-1.0, 0.0))
                .unwrap(),
            "-iX".parse::<PauliString>().unwrap()
        );
        assert_eq!(
            "iX".parse::<PauliString>()
                .unwrap()
                .div_complex_unit(Complex32::new(0.0, -1.0))
                .unwrap(),
            "-X".parse::<PauliString>().unwrap()
        );
        let invalid_divisor = "X"
            .parse::<PauliString>()
            .unwrap()
            .div_complex_unit(Complex32::new(0.5, 0.0))
            .unwrap_err();
        assert!(
            invalid_divisor
                .to_string()
                .contains("divisor not in (1, -1, 1j, -1j)")
        );
        assert_eq!(format!("{}", "iX".parse::<PauliString>().unwrap()), "+iX");

        let circuit: Circuit = "H 0".parse().unwrap();
        let instruction = "H 0".parse::<CircuitInstruction>().unwrap();
        assert_eq!(
            "Z".parse::<PauliString>().unwrap().after(&circuit).unwrap(),
            "X".parse::<PauliString>().unwrap()
        );
        assert_eq!(
            "X".parse::<PauliString>()
                .unwrap()
                .before(&instruction)
                .unwrap(),
            "Z".parse::<PauliString>().unwrap()
        );
    }

    #[test]
    fn pauli_string_from_unitary_matrix_matches_documented_examples() {
        assert_eq!(
            PauliString::from_unitary_matrix(
                &[
                    vec![
                        crate::Complex32::new(0.0, 1.0),
                        crate::Complex32::new(0.0, 0.0)
                    ],
                    vec![
                        crate::Complex32::new(0.0, 0.0),
                        crate::Complex32::new(0.0, -1.0)
                    ],
                ],
                crate::Endian::Little,
                false,
            )
            .unwrap(),
            "+iZ".parse::<PauliString>().unwrap()
        );
        assert_eq!(
            PauliString::from_unitary_matrix(
                &[
                    vec![
                        crate::Complex32::new(0.98768836, 0.15643446),
                        crate::Complex32::new(0.0, 0.0)
                    ],
                    vec![
                        crate::Complex32::new(0.0, 0.0),
                        crate::Complex32::new(-0.98768836, -0.15643446)
                    ],
                ],
                crate::Endian::Little,
                true,
            )
            .unwrap(),
            "+Z".parse::<PauliString>().unwrap()
        );
        assert_eq!(
            PauliString::from_unitary_matrix(
                &[
                    vec![
                        crate::Complex32::new(0.0, 0.0),
                        crate::Complex32::new(1.0, 0.0),
                        crate::Complex32::new(0.0, 0.0),
                        crate::Complex32::new(0.0, 0.0),
                    ],
                    vec![
                        crate::Complex32::new(1.0, 0.0),
                        crate::Complex32::new(0.0, 0.0),
                        crate::Complex32::new(0.0, 0.0),
                        crate::Complex32::new(0.0, 0.0),
                    ],
                    vec![
                        crate::Complex32::new(0.0, 0.0),
                        crate::Complex32::new(0.0, 0.0),
                        crate::Complex32::new(0.0, 0.0),
                        crate::Complex32::new(-1.0, 0.0),
                    ],
                    vec![
                        crate::Complex32::new(0.0, 0.0),
                        crate::Complex32::new(0.0, 0.0),
                        crate::Complex32::new(-1.0, 0.0),
                        crate::Complex32::new(0.0, 0.0),
                    ],
                ],
                crate::Endian::Little,
                false,
            )
            .unwrap(),
            "+XZ".parse::<PauliString>().unwrap()
        );
    }

    #[test]
    fn pauli_string_from_unitary_matrix_reports_remaining_error_shapes() {
        assert!("middle".parse::<crate::Endian>().is_err());

        let non_square = PauliString::from_unitary_matrix(
            &[
                vec![Complex32::new(1.0, 0.0), Complex32::new(0.0, 0.0)],
                vec![Complex32::new(0.0, 0.0)],
            ],
            crate::Endian::Little,
            false,
        )
        .unwrap_err();
        assert!(non_square.to_string().contains("matrix must be square"));

        let non_power_of_two = PauliString::from_unitary_matrix(
            &[
                vec![
                    Complex32::new(1.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                ],
                vec![
                    Complex32::new(0.0, 0.0),
                    Complex32::new(1.0, 0.0),
                    Complex32::new(0.0, 0.0),
                ],
                vec![
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(1.0, 0.0),
                ],
            ],
            crate::Endian::Little,
            false,
        )
        .unwrap_err();
        assert!(
            non_power_of_two
                .to_string()
                .contains("isn't a Pauli string matrix")
        );

        let no_non_zero = PauliString::from_unitary_matrix(
            &[
                vec![Complex32::new(0.0, 0.0), Complex32::new(0.0, 0.0)],
                vec![Complex32::new(0.0, 0.0), Complex32::new(1.0, 0.0)],
            ],
            crate::Endian::Little,
            false,
        )
        .unwrap_err();
        assert!(
            no_non_zero
                .to_string()
                .contains("row with no non-zero entries")
        );

        let two_non_zero = PauliString::from_unitary_matrix(
            &[
                vec![Complex32::new(1.0, 0.0), Complex32::new(1.0, 0.0)],
                vec![Complex32::new(0.0, 0.0), Complex32::new(1.0, 0.0)],
            ],
            crate::Endian::Little,
            false,
        )
        .unwrap_err();
        assert!(
            two_non_zero
                .to_string()
                .contains("two non-zero entries in the same row")
        );

        let inconsistent_flips = PauliString::from_unitary_matrix(
            &[
                vec![Complex32::new(1.0, 0.0), Complex32::new(0.0, 0.0)],
                vec![Complex32::new(1.0, 0.0), Complex32::new(0.0, 0.0)],
            ],
            crate::Endian::Little,
            false,
        )
        .unwrap_err();
        assert!(
            inconsistent_flips
                .to_string()
                .contains("Rows disagree about which qubits are flipped")
        );

        let inconsistent_phases = PauliString::from_unitary_matrix(
            &[
                vec![Complex32::new(1.0, 0.0), Complex32::new(0.0, 0.0)],
                vec![Complex32::new(0.0, 0.0), Complex32::new(0.0, 1.0)],
            ],
            crate::Endian::Little,
            false,
        )
        .unwrap_err();
        assert!(
            inconsistent_phases
                .to_string()
                .contains("doesn't have consistent phase flips")
        );
    }
}
