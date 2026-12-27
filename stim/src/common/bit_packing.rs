use super::{Result, StimError};
use ndarray::{Array2, ArrayView, ArrayView2, Dimension};
use std::borrow::Cow;

pub(crate) fn contiguous_slice<T: Copy, D: Dimension>(array: ArrayView<'_, T, D>) -> Cow<'_, [T]> {
    match array.to_slice() {
        Some(slice) => Cow::Borrowed(slice),
        None => Cow::Owned(array.iter().copied().collect()),
    }
}

// One table lookup expands a complete byte, including on targets without SIMD.
const UNPACK: [[bool; 8]; 256] = {
    let mut table = [[false; 8]; 256];
    let mut byte = 0;
    while byte < table.len() {
        let mut bit = 0;
        while bit < 8 {
            table[byte][bit] = byte & (1 << bit) != 0;
            bit += 1;
        }
        byte += 1;
    }
    table
};

fn unpack_into(bytes: &[u8], bits: &mut [bool]) {
    let (groups, tail) = bits.as_chunks_mut::<8>();
    for (chunk, &byte) in groups.iter_mut().zip(bytes) {
        *chunk = UNPACK[usize::from(byte)];
    }
    for (i, bit) in tail.iter_mut().enumerate() {
        *bit = (bytes[groups.len()] >> i) & 1 != 0;
    }
}

pub fn unpack_bits(bytes: &[u8], bit_len: usize) -> Vec<bool> {
    assert!(bytes.len() >= bit_len.div_ceil(8));
    let mut bits = vec![false; bit_len];
    unpack_into(bytes, &mut bits);
    bits
}

pub(crate) fn unpack_rows_array(bytes: &[u8], shots: usize, bit_len: usize) -> Array2<bool> {
    let stride = bit_len.div_ceil(8);
    assert_eq!(
        shots.checked_mul(stride),
        Some(bytes.len()),
        "invalid packed shape"
    );
    let mut bits = Array2::default((shots, bit_len));
    if bit_len != 0 {
        let rows = bits.as_slice_mut().unwrap().chunks_exact_mut(bit_len);
        for (src, dst) in bytes.chunks_exact(stride).zip(rows) {
            unpack_into(src, dst);
        }
    }
    bits
}

fn pack_into(bits: &[bool], bytes: &mut [u8]) {
    let (groups, tail) = bits.as_chunks::<8>();
    for (chunk, byte) in groups.iter().zip(bytes.iter_mut()) {
        *byte = chunk
            .iter()
            .rev()
            .fold(0, |acc, &v| (acc << 1) | u8::from(v));
    }
    if !tail.is_empty() {
        bytes[groups.len()] = tail
            .iter()
            .rev()
            .fold(0, |acc, &v| (acc << 1) | u8::from(v));
    }
}

pub fn pack_bits(bits: &[bool]) -> Vec<u8> {
    let mut bytes = vec![0; bits.len().div_ceil(8)];
    pack_into(bits, &mut bytes);
    bytes
}

pub(crate) fn pack_rows_array(rows: ArrayView2<'_, bool>, bit_len: usize) -> Result<Vec<u8>> {
    if rows.ncols() != bit_len {
        return Err(StimError::new(format!(
            "expected {bit_len} bits per shot, got {}",
            rows.ncols()
        )));
    }
    let stride = bit_len.div_ceil(8);
    let len = rows
        .nrows()
        .checked_mul(stride)
        .ok_or_else(|| StimError::new("packed row size overflow"))?;
    let mut bytes = vec![0; len];
    if stride != 0 {
        for (src, dst) in rows.rows().into_iter().zip(bytes.chunks_exact_mut(stride)) {
            if let Some(bits) = src.as_slice() {
                pack_into(bits, dst);
            } else {
                for (i, &bit) in src.iter().enumerate() {
                    dst[i / 8] |= u8::from(bit) << (i % 8);
                }
            }
        }
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_packed_byte_round_trips() {
        let bytes = (0..=u8::MAX).collect::<Vec<_>>();
        assert_eq!(pack_bits(&unpack_bits(&bytes, 8 * bytes.len())), bytes);
    }

    #[test]
    fn row_boundaries_padding_and_strides() {
        for width in 0..=33 {
            for height in [0, 1, 9] {
                let data = Array2::from_shape_fn((height, width), |(r, c)| (r + c) % 3 == 0);
                for view in [data.view(), data.t(), data.slice(ndarray::s![.., ..;-1])] {
                    let (shots, bits) = view.dim();
                    let packed = pack_rows_array(view, bits).unwrap();
                    assert_eq!(packed.len(), shots * bits.div_ceil(8));
                    assert_eq!(unpack_rows_array(&packed, shots, bits), view);
                    if bits % 8 != 0 {
                        for row in packed.chunks(bits.div_ceil(8)) {
                            assert_eq!(row.last().unwrap() >> (bits % 8), 0);
                        }
                    }
                }
            }
        }
        assert!(pack_rows_array(Array2::default((0, 2)).view(), 3).is_err());
    }
}
