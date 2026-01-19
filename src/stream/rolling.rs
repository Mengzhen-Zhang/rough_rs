use crate::algebra::tensor::TruncatedTensor;
use crate::stream::dyadic::DyadicTree;
use crate::algebra::errors::RoughError;

pub struct RollingSignature<'a> {
    tree: &'a DyadicTree,
    window_size: usize,
}

impl<'a> RollingSignature<'a> {
    /// Create a new rolling window view over a DyadicTree.
    pub fn new(tree: &'a DyadicTree, window_size: usize) -> Self {
        Self { tree, window_size }
    }

    /// Returns an iterator of signatures, moving one 'stride' at a time.
    /// Each signature represents the path action over 'window_size' increments.
    pub fn transform(&self, stride: usize) -> Vec<TruncatedTensor<f64>> {
        let mut results = Vec::new();
        let total_available = self.tree.len();

        if self.window_size > total_available {
            return results;
        }

        // Sliding the window across the leaf indices
        for start in (0..=total_available - self.window_size).step_by(stride) {
            let end = start + self.window_size;
            
            // Logarithmic query: O(log N)
            if let Ok(sig) = self.tree.query_indices(start, end) {
                results.push(sig);
            }
        }
        results
    }
}
