use std::sync::Arc;
use crate::algebra::{Context, TruncatedTensor, RoughError};
use super::path::LiePath;

/// A Dyadic Tree caches signatures of path segments for logarithmic interval queries.
pub struct DyadicTree {
    pub context: Arc<Context>,
    /// Flattened binary tree where nodes[1] is the root (total signature).
    /// Indexing: Left child of i is 2i, Right child is 2i+1.
    nodes: Vec<TruncatedTensor<f64>>,
    num_leaves: usize,
    depth: usize,
}

impl DyadicTree {
    /// Builds the tree from any object implementing LiePath.
    /// `num_increments` defines the resolution of the leaf nodes.
    pub fn new<P: LiePath>(
        path: &P, 
        start: f64, 
        end: f64, 
        num_increments: usize
    ) -> Result<Self, RoughError> {
        // 1. Ensure num_leaves is a power of 2 for a balanced tree
        let depth = (num_increments as f64).log2().ceil() as usize;
        let num_leaves = 1 << depth;
        let total_nodes = 2 * num_leaves;

        let dt = (end - start) / num_leaves as f64;
        let mut leaves = Vec::with_capacity(num_leaves);

        // 2. Compute signatures for the finest resolution (leaves)
        for i in 0..num_leaves {
            let t0 = start + i as f64 * dt;
            let t1 = start + (i + 1) as f64 * dt;
            leaves.push(path.signature(t0, t1)?);
        }

        // 3. Build the tree upwards using Chen's Identity (Tensor Multiplication)
        let mut nodes = vec![TruncatedTensor::new_zero(leaves[0].context.clone()); total_nodes];
        
        // Place leaves at the end of the array
        for (i, leaf) in leaves.into_iter().enumerate() {
            nodes[num_leaves + i] = leaf;
        }

        // Compute internal nodes: Parent = Left * Right
        for i in (1..num_leaves).rev() {
            let left = &nodes[2 * i];
            let right = &nodes[2 * i + 1];
            nodes[i] = left.try_multiply(right)?;
        }

        Ok(Self {
            context: nodes[1].context.clone(),
            nodes,
            num_leaves,
            depth,
        })
    }

    /// Query the signature of a range of dyadic blocks [start_idx, end_idx).
    /// This is a standard segment tree query in O(log N).
    pub fn query_indices(&self, mut l: usize, mut r: usize) -> Result<TruncatedTensor<f64>, RoughError> {
        let mut left_res = TruncatedTensor::new_identity(self.context.clone());
        let mut right_res = TruncatedTensor::new_identity(self.context.clone());

        l += self.num_leaves;
        r += self.num_leaves;

        while l < r {
            if l % 2 == 1 {
                left_res = left_res.try_multiply(&self.nodes[l])?;
                l += 1;
            }
            if r % 2 == 1 {
                r -= 1;
                right_res = self.nodes[r].try_multiply(&right_res)?;
            }
            l /= 2;
            r /= 2;
        }

        left_res.try_multiply(&right_res)
    }
}
