use std::path::Path;

use super::bit_packing::{contiguous_slice, pack_rows_array, unpack_rows_array};
use super::{Result, ShotDataFormat, StimError};
use ndarray::{Array2, ArrayView2, Axis};

pub(crate) fn shot_path<'a>(path: &'a Path, name: &str) -> Result<&'a str> {
    // The native API reserves an empty string for omitted optional files.
    if path.as_os_str().is_empty() {
        return Err(StimError::new(format!("{name} must not be empty")));
    }
    path.to_str()
        .ok_or_else(|| StimError::new(format!("{name} must be valid UTF-8")))
}

/// Reads shot data from a file in one of Stim's supported formats.
///
/// This function is the Rust equivalent of Python's `stim.read_shot_data_file`.
/// It reads measurement, detector, and observable data that was previously
/// written by Stim (or by [`write_shot_data_file`]) and returns it as a 2D
/// boolean array.
///
/// Each row of the returned array contains the concatenated measurement,
/// detector, and observable bits for a single shot. The total number of
/// columns equals `num_measurements + num_detectors + num_observables`.
///
/// # Arguments
///
/// * `filepath` - Path to the file to read data from.
/// * `format_name` - The format the data is stored in (see below).
/// * `num_measurements` - How many measurement bits there are per shot.
/// * `num_detectors` - How many detector bits there are per shot.
/// * `num_observables` - How many observable bits there are per shot.
///   Note that this refers to observables *stored in the file*, not
///   necessarily all observables from the original circuit.
///
/// # Supported formats
///
/// - [`ShotDataFormat::Bits01`] stores a line of zeros and ones per shot.
/// - [`ShotDataFormat::B8`] packs eight bits per byte, least significant bit first.
/// - [`ShotDataFormat::R8`] uses binary run-length encoding.
/// - [`ShotDataFormat::Ptb64`] transposes groups of 64 packed shots.
/// - [`ShotDataFormat::Dets`] lists named events such as `shot D0 D3 L1`.
/// - [`ShotDataFormat::Hits`] lists comma-separated indices of set bits.
///
/// See [Stim's result formats](https://github.com/quantumlib/Stim/blob/v1.16.0/doc/result_formats.md).
///
/// # Errors
///
/// Returns a [`StimError`] if the file path is not valid UTF-8, the file
/// cannot be read, or its contents do not match the declared format and
/// dimensions.
///
/// # Examples
///
/// Round-trip through [`ShotDataFormat::Bits01`].
///
/// ```
/// use stim::{read_shot_data_file, write_shot_data_file};
/// use ndarray::Array2;
///
/// let path = std::env::temp_dir().join("stim-doctest-read.01");
///
/// let data = Array2::from_shape_vec(
///     (2, 3),
///     vec![true, false, true, false, true, false],
/// ).expect("shape should be valid");
///
/// write_shot_data_file(data.view(), &path, stim::ShotDataFormat::Bits01, 3, 0, 0)
///     .expect("write should succeed");
///
/// let read_back = read_shot_data_file(&path, stim::ShotDataFormat::Bits01, 3, 0, 0)
///     .expect("read should succeed");
/// assert_eq!(read_back, data);
///
/// std::fs::remove_file(&path).expect("cleanup should succeed");
/// ```
pub fn read_shot_data_file(
    filepath: impl AsRef<Path>,
    format_name: ShotDataFormat,
    num_measurements: usize,
    num_detectors: usize,
    num_observables: usize,
) -> Result<Array2<bool>> {
    let data = read_shot_data_file_bit_packed(
        filepath,
        format_name,
        num_measurements,
        num_detectors,
        num_observables,
    )?;
    let bits = shot_width(num_measurements, num_detectors, num_observables)?;
    Ok(unpack_rows_array(
        data.as_slice().unwrap(),
        data.nrows(),
        bits,
    ))
}

/// Reads shots as two matrices. The first holds measurements followed by
/// detectors, and the second holds observables, with one row per shot.
pub fn read_shot_data_file_separate_observables(
    filepath: impl AsRef<Path>,
    format_name: ShotDataFormat,
    num_measurements: usize,
    num_detectors: usize,
    num_observables: usize,
) -> Result<(Array2<bool>, Array2<bool>)> {
    let shots = read_shot_data_file(
        filepath,
        format_name,
        num_measurements,
        num_detectors,
        num_observables,
    )?;
    let split = shot_width(num_measurements, num_detectors, 0)?;
    let (records, observables) = shots.view().split_at(Axis(1), split);
    Ok((records.to_owned(), observables.to_owned()))
}

/// Reads little-endian packed rows without expanding each bit to a boolean.
/// The shape is `(shots, ceil((measurements + detectors + observables) / 8))`.
/// Unused bits at the end of a row are zero.
pub fn read_shot_data_file_bit_packed(
    filepath: impl AsRef<Path>,
    format_name: ShotDataFormat,
    num_measurements: usize,
    num_detectors: usize,
    num_observables: usize,
) -> Result<Array2<u8>> {
    let path = shot_path(filepath.as_ref(), "filepath")?;
    let packed = stim_cxx::read_shot_data_file_packed(
        path,
        format_name.as_str(),
        num_measurements as u64,
        num_detectors as u64,
        num_observables as u64,
    )?;
    Array2::from_shape_vec(
        (packed.rows as usize, (packed.cols as usize).div_ceil(8)),
        packed.data,
    )
    .map_err(|err| StimError::new(err.to_string()))
}

/// Reads packed records and observables, padding each matrix's rows separately.
/// Observable bit zero starts at the low bit of the first byte even if the
/// preceding measurements and detectors end in the middle of a byte.
pub fn read_shot_data_file_bit_packed_separate_observables(
    filepath: impl AsRef<Path>,
    format_name: ShotDataFormat,
    num_measurements: usize,
    num_detectors: usize,
    num_observables: usize,
) -> Result<(Array2<u8>, Array2<u8>)> {
    let shots = read_shot_data_file_bit_packed(
        filepath,
        format_name,
        num_measurements,
        num_detectors,
        num_observables,
    )?;
    let split = shot_width(num_measurements, num_detectors, 0)?;
    let mut records = shots
        .view()
        .split_at(Axis(1), split.div_ceil(8))
        .0
        .to_owned();
    let shift = split % 8;
    if shift != 0 {
        records
            .column_mut(split / 8)
            .mapv_inplace(|b| b & ((1 << shift) - 1));
    }
    let observables =
        Array2::from_shape_fn((shots.nrows(), num_observables.div_ceil(8)), |(r, c)| {
            let col = split / 8 + c;
            let pair = [
                shots[[r, col]],
                shots.get((r, col + 1)).copied().unwrap_or(0),
            ];
            (u16::from_le_bytes(pair) >> shift) as u8
        });
    Ok((records, observables))
}

fn shot_width(measurements: usize, detectors: usize, observables: usize) -> Result<usize> {
    measurements
        .checked_add(detectors)
        .and_then(|n| n.checked_add(observables))
        .ok_or_else(|| StimError::new("shot data width overflow"))
}

/// Writes shot data to a file in one of Stim's supported formats.
///
/// This function is the Rust equivalent of Python's `stim.write_shot_data_file`.
/// It serializes a 2D boolean array of measurement/detector/observable data
/// into one of Stim's shot-data file formats.
///
/// Each row of `data` must contain exactly
/// `num_measurements + num_detectors + num_observables` columns. The columns
/// are interpreted in that order: measurements first, then detectors, then
/// observables.
///
/// # Arguments
///
/// * `data` - Boolean matrix of shape `(num_shots, total_bits)` where
///   `total_bits = num_measurements + num_detectors + num_observables`.
/// * `filepath` - Path to the file to write data to.
/// * `format_name` - A [`ShotDataFormat`]. [`ShotDataFormat::Ptb64`] requires
///   a multiple of 64 shots.
/// * `num_measurements` - How many measurement bits there are per shot.
/// * `num_detectors` - How many detector bits there are per shot.
/// * `num_observables` - How many observable bits there are per shot.
///   Note that this refers to observables *in the given shot data*, not
///   necessarily all observables from the original circuit.
///
/// # Errors
///
/// Returns a [`StimError`] if the file path is not valid UTF-8, the row
/// width does not match the declared dimensions, or the file cannot be
/// written.
///
/// # Examples
///
/// Write two shots of three measurement bits with [`ShotDataFormat::Bits01`].
///
/// ```
/// use stim::write_shot_data_file;
/// use ndarray::Array2;
///
/// let path = std::env::temp_dir().join("stim-doctest-write.01");
///
/// let data = Array2::from_shape_vec(
///     (2, 3),
///     vec![true, false, true, false, true, false],
/// ).expect("shape should be valid");
///
/// write_shot_data_file(data.view(), &path, stim::ShotDataFormat::Bits01, 3, 0, 0)
///     .expect("write should succeed");
///
/// let contents = std::fs::read_to_string(&path)
///     .expect("file should be readable");
/// assert_eq!(contents, "101\n010\n");
///
/// std::fs::remove_file(&path).expect("cleanup should succeed");
/// ```
pub fn write_shot_data_file(
    data: ArrayView2<'_, bool>,
    filepath: impl AsRef<Path>,
    format_name: ShotDataFormat,
    num_measurements: usize,
    num_detectors: usize,
    num_observables: usize,
) -> Result<()> {
    let path = shot_path(filepath.as_ref(), "filepath")?;
    let bit_len = shot_width(num_measurements, num_detectors, num_observables)?;
    let packed = pack_rows_array(data, bit_len)?;
    stim_cxx::write_shot_data_file_bit_packed(
        &packed,
        data.nrows() as u64,
        path,
        format_name.as_str(),
        num_measurements as u64,
        num_detectors as u64,
        num_observables as u64,
    )
    .map_err(StimError::from)
}

/// Writes rows packed as in [`read_shot_data_file_bit_packed`].
/// Validates the width before opening the output file. Padding bits are ignored.
pub fn write_shot_data_file_bit_packed(
    data: ArrayView2<'_, u8>,
    filepath: impl AsRef<Path>,
    format_name: ShotDataFormat,
    num_measurements: usize,
    num_detectors: usize,
    num_observables: usize,
) -> Result<()> {
    let stride = shot_width(num_measurements, num_detectors, num_observables)?.div_ceil(8);
    if stride != data.ncols() {
        return Err(StimError::new(format!(
            "expected {stride} bytes per shot, got {}",
            data.ncols()
        )));
    }
    let path = shot_path(filepath.as_ref(), "filepath")?;
    let shots = data.nrows() as u64;
    stim_cxx::write_shot_data_file_bit_packed(
        &contiguous_slice(data),
        shots,
        path,
        format_name.as_str(),
        num_measurements as u64,
        num_detectors as u64,
        num_observables as u64,
    )
    .map_err(StimError::from)
}

#[cfg(test)]
mod tests {
    use super::{ShotDataFormat, read_shot_data_file, write_shot_data_file};
    use crate::test_util::{bool_matrix, unique_temp_path};
    use std::fs;

    #[test]
    fn shot_data_file_round_trips_measurement_rows_in_01_format() {
        let path = unique_temp_path("shot-data-01").with_extension("01");
        let data = vec![
            vec![false, true, false, true],
            vec![true, true, false, false],
            vec![false, false, false, true],
        ];

        write_shot_data_file(
            bool_matrix(data.clone()).view(),
            &path,
            ShotDataFormat::Bits01,
            4,
            0,
            0,
        )
        .expect("write should succeed");

        let read_back = read_shot_data_file(&path, ShotDataFormat::Bits01, 4, 0, 0)
            .expect("read should succeed");
        assert_eq!(read_back, bool_matrix(data.clone()));
        assert_eq!(
            fs::read_to_string(&path).expect("written file should read as text"),
            "0101\n1100\n0001\n"
        );

        fs::remove_file(path).expect("temporary file should delete");
    }

    #[test]
    fn shot_data_file_round_trips_all_width_kinds_in_b8_format() {
        let path = unique_temp_path("shot-data-b8").with_extension("b8");
        let data = vec![
            vec![false, true, true, false, true, false, true],
            vec![true, false, false, true, false, true, false],
            vec![true, true, false, false, false, false, true],
        ];

        write_shot_data_file(
            bool_matrix(data.clone()).view(),
            &path,
            ShotDataFormat::B8,
            2,
            3,
            2,
        )
        .expect("write should succeed");

        let read_back = read_shot_data_file(&path, ShotDataFormat::B8, 2, 3, 2)
            .expect("mixed-width read should succeed");
        assert_eq!(read_back, bool_matrix(data.clone()));

        fs::remove_file(path).expect("temporary file should delete");
    }

    #[test]
    fn shot_data_file_round_trips_detector_and_observable_rows_in_dets_format() {
        let path = unique_temp_path("shot-data-dets").with_extension("dets");
        let data = vec![
            vec![false, false, false, false, false, false],
            vec![true, false, true, false, true, false],
            vec![false, true, false, true, false, true],
        ];

        write_shot_data_file(
            bool_matrix(data.clone()).view(),
            &path,
            ShotDataFormat::Dets,
            0,
            4,
            2,
        )
        .expect("write should succeed");

        let read_back = read_shot_data_file(&path, ShotDataFormat::Dets, 0, 4, 2)
            .expect("dets read should succeed");
        assert_eq!(read_back, bool_matrix(data.clone()));
        assert_eq!(
            fs::read_to_string(&path).expect("written file should read as text"),
            "shot\nshot D0 D2 L0\nshot D1 D3 L1\n"
        );

        fs::remove_file(path).expect("temporary file should delete");
    }

    #[test]
    fn write_shot_data_file_rejects_inconsistent_row_widths() {
        let path = unique_temp_path("shot-data-invalid-width").with_extension("01");
        let data = bool_matrix(vec![vec![true, false, true]]);

        let error = write_shot_data_file(data.view(), &path, ShotDataFormat::Bits01, 4, 0, 0)
            .expect_err("write should fail");

        assert_eq!(error.message(), "expected 4 bits per shot, got 3");
        assert!(
            !path.exists(),
            "validation should fail before any file is created"
        );
    }

    #[cfg(unix)]
    #[test]
    fn shot_data_file_rejects_non_utf8_paths() {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;

        let invalid_path =
            std::path::PathBuf::from(OsString::from_vec(vec![0x66, 0x6f, 0x80, 0x6f]));
        let data = vec![vec![true, false, true]];

        let write_error = write_shot_data_file(
            bool_matrix(data).view(),
            &invalid_path,
            ShotDataFormat::Bits01,
            3,
            0,
            0,
        )
        .expect_err("write should fail");
        assert_eq!(write_error.message(), "filepath must be valid UTF-8");

        let read_error = read_shot_data_file(&invalid_path, ShotDataFormat::Bits01, 3, 0, 0)
            .expect_err("read should fail");
        assert_eq!(read_error.message(), "filepath must be valid UTF-8");
    }
}
