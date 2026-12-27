pub fn normalize_index(index: isize, len: usize) -> Option<usize> {
    let len = len as isize;
    let index = if index < 0 { len + index } else { index };
    (0..len).contains(&index).then_some(index as usize)
}

pub fn slice_bounds(
    len: isize,
    start: Option<isize>,
    stop: Option<isize>,
    step: isize,
) -> (isize, usize) {
    let normalize = |value: isize| if value < 0 { len + value } else { value };

    let (start, stop) = match step.cmp(&0) {
        std::cmp::Ordering::Greater => (
            start.map(normalize).unwrap_or(0).clamp(0, len),
            stop.map(normalize).unwrap_or(len).clamp(0, len),
        ),
        std::cmp::Ordering::Less => (
            start.map(normalize).unwrap_or(len - 1).clamp(-1, len - 1),
            stop.map(normalize).unwrap_or(-1).clamp(-1, len - 1),
        ),
        std::cmp::Ordering::Equal => unreachable!(),
    };

    let distance = if step > 0 { stop - start } else { start - stop };
    if distance <= 0 {
        (0, 0)
    } else {
        (start, (distance as usize).div_ceil(step.unsigned_abs()))
    }
}

/// Lazily reads top-level instructions and repeat blocks in either direction.
#[derive(Clone, Debug)]
pub struct TopLevelItems<T, I> {
    source: T,
    indices: std::ops::Range<usize>,
    get: fn(&T, usize) -> I,
}

impl<T, I> TopLevelItems<T, I> {
    pub(crate) fn new(source: T, len: usize, get: fn(&T, usize) -> I) -> Self {
        Self {
            source,
            indices: 0..len,
            get,
        }
    }
}

impl<T, I> Iterator for TopLevelItems<T, I> {
    type Item = I;

    fn next(&mut self) -> Option<I> {
        self.nth(0)
    }

    fn nth(&mut self, n: usize) -> Option<I> {
        self.indices.nth(n).map(|i| (self.get)(&self.source, i))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.indices.size_hint()
    }
}

impl<T, I> DoubleEndedIterator for TopLevelItems<T, I> {
    fn next_back(&mut self) -> Option<I> {
        self.nth_back(0)
    }

    fn nth_back(&mut self, n: usize) -> Option<I> {
        self.indices
            .nth_back(n)
            .map(|i| (self.get)(&self.source, i))
    }
}

impl<T, I> ExactSizeIterator for TopLevelItems<T, I> {}
impl<T, I> std::iter::FusedIterator for TopLevelItems<T, I> {}

#[cfg(test)]
mod tests {
    use super::slice_bounds;

    #[test]
    fn python_slices_clip_bounds_and_support_extreme_steps() {
        assert_eq!(slice_bounds(5, None, None, -2), (4, 3));
        assert_eq!(slice_bounds(5, None, Some(-1), -1), (0, 0));
        assert_eq!(slice_bounds(5, Some(-7), Some(25), 3), (0, 2));
        assert_eq!(slice_bounds(0, None, None, -1), (0, 0));
        assert_eq!(slice_bounds(5, Some(2), None, isize::MAX), (2, 1));
        assert_eq!(slice_bounds(5, None, None, isize::MIN), (4, 1));
    }
}
