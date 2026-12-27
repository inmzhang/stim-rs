use std::{borrow::Cow, collections::BTreeMap};

use crate::{Result, StimError};

pub(crate) fn detector_indices(
    only: Option<&[u64]>,
    count: impl FnOnce() -> u64,
) -> Result<Cow<'_, [u64]>> {
    if let Some(indices) = only {
        return Ok(Cow::Borrowed(indices));
    }
    let n = count();
    let mut indices = Vec::new();
    indices
        .try_reserve_exact(usize::try_from(n).map_err(|_| StimError::new("too many detectors"))?)
        .map_err(|_| StimError::new("too many detectors to list their coordinates"))?;
    indices.extend(0..n);
    Ok(Cow::Owned(indices))
}

pub fn coordinate_entries_to_map(
    entries: Vec<stim_cxx::CoordinateEntryData>,
) -> BTreeMap<u64, Vec<f64>> {
    entries
        .into_iter()
        .map(|entry| (entry.index, entry.coords))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::coordinate_entries_to_map;

    #[test]
    fn coordinates_preserve_indices() {
        assert_eq!(
            coordinate_entries_to_map(vec![stim_cxx::CoordinateEntryData {
                index: 4,
                coords: vec![1.5, 2.5],
            }]),
            std::collections::BTreeMap::from([(4, vec![1.5, 2.5])])
        );
    }
}
