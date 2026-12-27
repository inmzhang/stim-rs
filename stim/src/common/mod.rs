pub(crate) mod bit_packing;
pub(crate) mod bridge;
pub(crate) mod error;
pub(crate) mod io;
pub(crate) mod options;
pub(crate) mod parse;
pub(crate) mod slicing;

/// A 32-bit complex number.
///
/// This is a type alias for [`num_complex::Complex<f32>`], matching the
/// precision Stim uses internally for gate arguments and unitary matrix
/// entries.
///
/// # Examples
///
/// ```
/// let z = stim::Complex32::new(1.0, -0.5);
/// assert_eq!(z.re, 1.0);
/// assert_eq!(z.im, -0.5);
/// ```
pub type Complex32 = num_complex::Complex<f32>;

pub(crate) fn decode_complex(data: &[f32]) -> Vec<Complex32> {
    data.as_chunks::<2>()
        .0
        .iter()
        .map(|&[re, im]| Complex32::new(re, im))
        .collect()
}

pub use bridge::upstream_commit;
pub use error::{Result, StimError};
pub use io::{
    read_shot_data_file, read_shot_data_file_bit_packed,
    read_shot_data_file_bit_packed_separate_observables, read_shot_data_file_separate_observables,
    write_shot_data_file, write_shot_data_file_bit_packed,
};
pub use options::{Endian, OpenQasmVersion, SatProblemFormat, ShotDataFormat};

pub(crate) fn write_tag(f: &mut std::fmt::Formatter<'_>, tag: &str) -> std::fmt::Result {
    use std::fmt::Write;
    if tag.is_empty() {
        return Ok(());
    }
    f.write_str("[")?;
    for c in tag.chars() {
        match c {
            ']' => f.write_str("\\C")?,
            '\\' => f.write_str("\\B")?,
            '\n' => f.write_str("\\n")?,
            '\r' => f.write_str("\\r")?,
            _ => f.write_char(c)?,
        }
    }
    f.write_str("]")
}

fn write_numbers(
    f: &mut std::fmt::Formatter<'_>,
    values: &[f64],
    open: &str,
    close: &str,
) -> std::fmt::Result {
    if let Some((first, rest)) = values.split_first() {
        write!(f, "{open}{first}")?;
        for value in rest {
            write!(f, ",{value}")?;
        }
        f.write_str(close)?;
    }
    Ok(())
}

pub(crate) fn write_parens_args(f: &mut std::fmt::Formatter<'_>, args: &[f64]) -> std::fmt::Result {
    write_numbers(f, args, "(", ")")
}

pub(crate) fn write_coords(f: &mut std::fmt::Formatter<'_>, coords: &[f64]) -> std::fmt::Result {
    write_numbers(f, coords, "[coords ", "]")
}

pub(crate) fn write_repeat_block(
    f: &mut std::fmt::Formatter<'_>,
    name: &str,
    tag: &str,
    count: u64,
    body: &impl std::fmt::Display,
) -> std::fmt::Result {
    f.write_str(name)?;
    write_tag(f, tag)?;
    writeln!(f, " {count} {{")?;
    for line in body.to_string().lines() {
        writeln!(f, "    {line}")?;
    }
    f.write_str("}")
}

// Keep Eq, Ord and Hash consistent for signed zero and for NaNs in user coordinates.
pub(crate) fn compare_f64_slices(a: &[f64], b: &[f64]) -> std::cmp::Ordering {
    for (x, y) in a.iter().zip(b) {
        if x != y {
            let order = x.total_cmp(y);
            if !order.is_eq() {
                return order;
            }
        }
    }
    a.len().cmp(&b.len())
}

pub(crate) fn hash_f64_slice(values: &[f64], state: &mut impl std::hash::Hasher) {
    use std::hash::Hash;
    values.len().hash(state);
    for &x in values {
        (if x == 0.0 { 0 } else { x.to_bits() }).hash(state);
    }
}
