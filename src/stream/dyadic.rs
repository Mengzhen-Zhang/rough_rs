use std::sync::Arc;
use rayon::prelude::*;
use crate::algebra::{Context, TruncatedTensor, RoughError};
use super::path::LiePath;

/// A Dyadic Tree caches signatures of path segments for logarithmic interval queries.
/// Construction is parallelized using Rayon to satisfy Chen's Identity across levels.
pub struct DyadicTree {
    pub context: Arc<Context>,
    /// Flattened binary tree where nodes[1] is the root (total signature).
    /// Indexing: Left child of i is 2i, Right child is 2i+1.
    nodes: Vec<TruncatedTensor<f64>>,
    num_leaves: usize,
    depth: usize,
}

impl DyadicTree {
    pub fn len(&self) -> usize {
        self.num_leaves
    }

    /// Builds the tree from any object implementing LiePath + Sync.
    /// `num_increments` defines the resolution of the leaf nodes.
    pub fn new<P: LiePath + Sync>(
        path: &P, 
        start: f64, 
        end: f64, 
        num_increments: usize
    ) -> Result<Self, RoughError> {
        // 1. Calculate tree dimensions
        let depth = (num_increments as f64).log2().ceil() as usize;
        let num_leaves = 1 << depth;
        let total_nodes = 2 * num_leaves;
        let dt = (end - start) / num_leaves as f64;

        // 2. Parallel Leaf Computation
        // Map-reduce style integration of path segments
        let leaves: Result<Vec<TruncatedTensor<f64>>, RoughError> = (0..num_leaves)
            .into_par_iter()
            .map(|i| {
                let t0 = start + i as f64 * dt;
                let t1 = start + (i + 1) as f64 * dt;
                path.signature(t0, t1)
            })
            .collect();

        let leaves = leaves?;
        let context = leaves[0].context.clone();

        // 3. Initialize nodes with the computed leaves
        // We use a dummy zero tensor for internal nodes initially
        let mut nodes = vec![TruncatedTensor::new_zero(context.clone()); total_nodes];
        
        for (i, leaf) in leaves.into_iter().enumerate() {
            nodes[num_leaves + i] = leaf;
        }

        // 4. Parallel Level-by-Level Construction
        // We move upwards from the bottom of the tree.
        // Each level d depends on level d+1, so we parallelize within each level.
        for d in (0..depth).rev() {
            let layer_size = 1 << d;
            
            // We split the nodes to satisfy Rust's borrow checker:
            // current_parents are being written to, children are being read.
            let (parents, children) = nodes.split_at_mut(layer_size * 2);
            let current_parents = &mut parents[layer_size..layer_size * 2];

            let results: Result<Vec<TruncatedTensor<f64>>, RoughError> = (0..layer_size)
                .into_par_iter()
                .map(|i| {
                    let left = &children[2 * i];
                    let right = &children[2 * i + 1];
                    // Chen's Identity: S_ac = S_ab * S_bc
                    left.try_multiply(right)
                })
                .collect();
            
            for (i, tensor) in results?.into_iter().enumerate() {
                current_parents[i] = tensor;
            }
        }

        Ok(Self {
            context,
            nodes,
            num_leaves,
            depth,
        })
    }

    /// Query the signature of a range of dyadic blocks [start_idx, end_idx).
    /// This respects non-commutative tensor multiplication in O(log N).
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

    /// Utility to get the total signature of the path (the root node).
    pub fn total_signature(&self) -> &TruncatedTensor<f64> {
        &self.nodes[1]
    }
}
