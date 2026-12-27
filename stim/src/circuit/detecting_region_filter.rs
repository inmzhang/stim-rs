use std::collections::BTreeMap;

use crate::{DemTarget, Result, StimError};

/// A filter that selects which detecting regions to return from a circuit
/// analysis.
///
/// When querying a circuit for its detecting regions (via methods like
/// `Circuit::detecting_regions`), you often want only a subset of the
/// results rather than every detector and observable in the entire
/// circuit. This enum encodes the available filtering strategies:
///
/// - [`AllDetectors`](Self::AllDetectors) -- include every detector.
/// - [`AllObservables`](Self::AllObservables) -- include every logical
///   observable.
/// - [`Target`](Self::Target) -- include a single specific
///   [`DemTarget`](crate::DemTarget) (one detector or one observable).
/// - [`DetectorCoordinatePrefix`](Self::DetectorCoordinatePrefix) --
///   include only detectors whose coordinate vector starts with a given
///   prefix. This is useful for spatially filtering detectors in a
///   layout where coordinates encode physical qubit positions.
///
/// # Examples
///
/// ```
/// use stim::DetectingRegionFilter;
///
/// // Select all detectors in the circuit.
/// let filter = DetectingRegionFilter::AllDetectors;
///
/// // Select only detectors whose first two coordinates are (1.0, 2.0).
/// let spatial = DetectingRegionFilter::DetectorCoordinatePrefix(vec![1.0, 2.0]);
///
/// // Select a single specific target.
/// let target = stim::DemTarget::relative_detector_id(3).expect("valid id");
/// let single = DetectingRegionFilter::Target(target);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub enum DetectingRegionFilter {
    /// Match all detectors in the circuit.
    AllDetectors,
    /// Match all logical observables in the circuit.
    AllObservables,
    /// Match a single specific [`DemTarget`](crate::DemTarget) (either a
    /// detector or a logical observable).
    Target(DemTarget),
    /// Match detectors whose coordinate vector starts with the given
    /// floating-point prefix. NaN skips a position even if it is absent.
    /// Infinite coordinates are invalid.
    ///
    /// For example, a prefix of `[1.0, 2.0]` matches any detector whose
    /// first two coordinates are `1.0` and `2.0`, regardless of how many
    /// additional coordinate values follow. This is especially useful in
    /// surface-code-like layouts where coordinates encode spatial
    /// positions and you want to filter detectors by region.
    DetectorCoordinatePrefix(Vec<f64>),
}

impl DetectingRegionFilter {
    pub(crate) fn validate(&self) -> Result<()> {
        match self {
            Self::Target(target) if target.is_separator() => Err(StimError::new(
                "a separator cannot select a detecting region",
            )),
            Self::DetectorCoordinatePrefix(prefix) if prefix.iter().any(|x| x.is_infinite()) => {
                Err(StimError::new("coordinate prefixes must be finite or NaN"))
            }
            _ => Ok(()),
        }
    }

    pub(crate) fn append_matching_targets(
        &self,
        coordinates: &BTreeMap<u64, Vec<f64>>,
        targets: &mut Vec<String>,
    ) {
        match self {
            Self::AllDetectors => targets.push("D".into()),
            Self::AllObservables => targets.push("L".into()),
            Self::Target(target) => targets.push(target.to_string()),
            Self::DetectorCoordinatePrefix(prefix) => {
                for (index, coords) in coordinates {
                    if prefix
                        .iter()
                        .enumerate()
                        .all(|(k, p)| p.is_nan() || coords.get(k) == Some(p))
                    {
                        targets.push(format!("D{index}"));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::DetectingRegionFilter;

    #[test]
    fn coordinate_prefix_filter_skips_non_matching_detectors() {
        let mut matches = Vec::new();
        DetectingRegionFilter::DetectorCoordinatePrefix(vec![1., 2.]).append_matching_targets(
            &std::collections::BTreeMap::from([(0, vec![1., 2.]), (1, vec![1., 3.])]),
            &mut matches,
        );
        assert_eq!(matches, ["D0"]);
    }
}
