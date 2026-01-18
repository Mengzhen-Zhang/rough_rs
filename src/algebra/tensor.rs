use ndarray::{Array1, ArrayView1, Zip, s};
use rayon::prelude::*;
use std::{ops::{Add, Sub}, sync::Arc};
use crate::algebra::{errors::RoughError, lie::{HallBasis, generate_hall_basis}};
use serde::{Serialize, Deserialize};

/// Metadata for the tensor space to avoid recalculating offsets and sizes
#[derive(Debug, Clone)]
pub struct Context {
    pub width: usize,
    pub depth: usize,
    offsets: Vec<usize>,
    total_size: usize,
    /// Pre-computed Hall Basis for Lie Algebra operations
    pub lie_basis: Arc<HallBasis>,
}

impl PartialEq for Context {
    fn eq(&self, other: &Self) -> bool {
        // 1. Fast cheap checks
        if self.width != other.width 
            || self.depth != other.depth 
            || self.total_size != other.total_size 
        {
            return false;
        }

        // 2. Optimization: Check if they point to the EXACT same memory.
        // This makes comparing cloned Contexts O(1).
        if Arc::ptr_eq(&self.lie_basis, &other.lie_basis) {
            return true;
        }

        // 3. Fallback: Structural check
        // Only necessary if we have two different Context objects that happen 
        // to define the same math space.
        self.offsets == other.offsets && self.lie_basis == other.lie_basis
    }
}

// Good practice to implement Eq since Context represents a mathematical space
impl Eq for Context {}

impl Context {
    /// Creates a new context with checked arithmetic to prevent overflow
    pub fn try_new(width: usize, depth: usize) -> Result<Self, RoughError> {
        let mut offsets = Vec::with_capacity(depth + 1);
        let mut current_offset: usize = 0;

        for k in 0..=depth {
            offsets.push(current_offset);
            
            let level_size = width.checked_pow(k as u32)
                .ok_or(RoughError::DepthOverflow)?;
            
            current_offset = current_offset.checked_add(level_size)
                .ok_or(RoughError::DepthOverflow)?;
        }

        // Generate the basis once here
        let basis = generate_hall_basis(width, depth);

        Ok(Self {
            width,
            depth,
            offsets,
            total_size: current_offset,
            lie_basis: Arc::new(basis),
        })
    }

    #[inline]
    pub fn total_size(&self) -> usize {
        self.total_size
    }

    #[inline]
    pub fn get_level_range(&self, k: usize) -> Result<(usize, usize), RoughError> {
        let start = *self.offsets.get(k).ok_or(RoughError::InvalidIndex)?;
        let size = self.width.checked_pow(k as u32).ok_or(RoughError::DepthOverflow)?;
        Ok((start, size))
    }
}

/// A Truncated Tensor in T^(N)(V) stored as a contiguous flat array
#[derive(Clone)]
pub struct TruncatedTensor<S = f64> {
    pub context: Arc<Context>,
    pub data: Array1<S>,
}

impl<S> TruncatedTensor<S> 
where 
    S: ndarray::LinalgScalar + Default + Copy + Send + Sync + From<f64> 
{
    pub fn new_zero(context: Arc<Context>) -> Self {
        let size = context.total_size();
        Self {
            context,
            data: Array1::from_elem(size, S::default()),
        }
    }

    pub fn new_identity(context: Arc<Context>) -> Self {
        let mut tensor = Self::new_zero(context);
        if let Some(val) = tensor.data.get_mut(0) {
            *val = S::from(1.0);
        }
        tensor
    }

    pub fn get_level(&self, k: usize) -> Result<ArrayView1<S>, RoughError> {
        let (start, size) = self.context.get_level_range(k)?;
        Ok(self.data.slice(s![start..start + size]))
    }

    /// Chen's Identity: (A ⊗ B)_k = Σ_{j=0}^k A_j ⊗ B_{k-j}
    pub fn try_multiply(&self, other: &Self) -> Result<Self, RoughError> {
        if self.context != other.context {
            return Err(RoughError::DimensionMismatch {
                expected: self.context.width,
                found: other.context.width,
            });
        }

        let mut result = Self::new_zero(self.context.clone());
        
        for k in 0..=self.context.depth {
            let (offset_k, size_k) = self.context.get_level_range(k)?;
            
            // We project the ndarray slice to a standard slice for optimized chunking
            let mut target_view = result.data.slice_mut(s![offset_k..offset_k + size_k]);
            let target_slice = target_view.as_slice_mut().ok_or(RoughError::InvalidIndex)?;

            for j in 0..=k {
                let lhs = self.get_level(j)?;
                let rhs = other.get_level(k - j)?;
                
                let lhs_slice = lhs.as_slice().ok_or(RoughError::InvalidIndex)?;
                let rhs_slice = rhs.as_slice().ok_or(RoughError::InvalidIndex)?;

                self.add_outer_product(lhs_slice, rhs_slice, target_slice);
            }
        }
        Ok(result)
    }

    /// Optimized AXPY-style outer product: target += lhs ⊗ rhs
    fn add_outer_product(&self, lhs: &[S], rhs: &[S], target: &mut [S]) {
        let rhs_len = rhs.len();
        
        // Switch to parallel execution for sufficiently large workloads
        if lhs.len() * rhs_len < 1024 {
            target.chunks_exact_mut(rhs_len)
                .zip(lhs.iter())
                .for_each(|(out_row, &l_val)| {
                    // Loop vectorizer target
                    for (out_val, &r_val) in out_row.iter_mut().zip(rhs.iter()) {
                        *out_val = *out_val + (l_val * r_val);
                    }
                });
        } else {
            target.par_chunks_exact_mut(rhs_len)
                .zip(lhs.par_iter())
                .for_each(|(out_row, &l_val)| {
                    for (out_val, &r_val) in out_row.iter_mut().zip(rhs.iter()) {
                        *out_val = *out_val + (l_val * r_val);
                    }
                });
        }
    }

    pub fn add_scaled_assign(&mut self, other: &Self, scale: S) {
        // Zip is highly optimized in ndarray for contiguous arrays
        ndarray::Zip::from(&mut self.data)
            .and(&other.data)
            .for_each(|s_val, &o_val| {
                *s_val = *s_val + (o_val * scale);
            });
    }
}
