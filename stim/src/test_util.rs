use ndarray::Array2;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

pub(crate) fn unique_temp_path(name: &str) -> PathBuf {
    static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("stim-rs-{name}-{}-{id}", std::process::id()))
}

pub(crate) fn bool_matrix(rows: Vec<Vec<bool>>) -> Array2<bool> {
    let nrows = rows.len();
    let ncols = rows.first().map_or(0, Vec::len);
    Array2::from_shape_vec((nrows, ncols), rows.into_iter().flatten().collect())
        .expect("rows should be rectangular")
}

pub(crate) fn unpack_rows(packed: &[u8], bits_per_row: usize) -> Vec<Vec<bool>> {
    assert!((1..=8).contains(&bits_per_row));
    packed
        .iter()
        .map(|byte| (0..bits_per_row).map(|i| byte & (1 << i) != 0).collect())
        .collect()
}
