use faer::{Accum, Mat, MatRef, Par, unzip};
// use ndarray::{Array1, ArrayView1, Zip, s};
use rayon::prelude::*;
use std::sync::Arc;
use crate::algebra::{errors::RoughError, lie::{HallBasis, generate_hall_basis}};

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
    pub fn try_new(width: usize, depth: usize) -> Result<Self, RoughError> {
        let mut offsets = Vec::with_capacity(depth + 1);
        let mut current_offset: usize = 0;

        for k in 0..=depth {
            offsets.push(current_offset);
            let level_size = width.checked_pow(k as u32).ok_or(RoughError::DepthOverflow)?;
            current_offset = current_offset.checked_add(level_size).ok_or(RoughError::DepthOverflow)?;
        }

        Ok(Self {
            width,
            depth,
            offsets,
            total_size: current_offset,
            lie_basis: Arc::new(generate_hall_basis(width, depth)),
        })
    }

    #[inline] pub fn total_size(&self) -> usize { self.total_size }

    #[inline]
    pub fn get_level_range(&self, k: usize) -> Result<(usize, usize), RoughError> {
        let start = *self.offsets.get(k).ok_or(RoughError::InvalidIndex)?;
        let size = self.width.checked_pow(k as u32).ok_or(RoughError::DepthOverflow)?;
        Ok((start, size))
    }
}

/// A Truncated Tensor stored as a faer Matrix (N x 1)
#[derive(Clone)]
pub struct TruncatedTensor<S = f64> {
    pub context: Arc<Context>,
    pub data: Mat<S>, 
}

impl<S> TruncatedTensor<S> 
where 
    S: faer_traits::RealField + faer_traits::MulByRef  + Copy + Send + Sync + From<f64> 
{
    pub fn new_zero(context: Arc<Context>) -> Self {
        let size = context.total_size();
        Self {
            context,
            data: Mat::zeros(size, 1),
        }
    }

    pub fn new_identity(context: Arc<Context>) -> Self {
        let mut tensor = Self::new_zero(context);
	tensor.data[(0, 0)] = S::from(1.0);
        tensor
    }

    pub fn get_level(&self, k: usize) -> Result<MatRef<'_, S>, RoughError> {
        let (start, size) = self.context.get_level_range(k)?;
        // submatrix(row_start, col_start, nrows, ncols)
        Ok(self.data.as_ref().submatrix(start, 0, size, 1))
    }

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
            let mut target_level = result.data.as_mut().submatrix_mut(offset_k, 0, size_k, 1);

            for j in 0..=k {
                let lhs = self.get_level(j)?;
                let rhs = other.get_level(k - j)?;
		let rhs_len = rhs.nrows();

		for i_idx in 0..lhs.nrows() {
                    let l_val = lhs[(i_idx, 0)];
                    if l_val == S::from(0.0) { continue; }
                    
                    // HIGH PERFORMANCE:
                    // We take a mutable slice of the target level and an immutable slice of the rhs.
                    // faer's zip! macro will vectorize this addition.
                    let target_start = offset_k + i_idx * rhs_len;
                    let mut target_slice = result.data.as_mut().submatrix_mut(target_start, 0, rhs_len, 1);
                    
                    faer::zip!(target_slice.as_mut(), rhs.as_ref()).for_each(|unzip!(dst, r)| {
			*dst = *dst + (l_val * *r);
                    });
		}
            }
        }
        Ok(result)
    }

    pub fn add_scaled_assign(&mut self, other: &Self, scale: S) {
        faer::zip!(self.data.as_mut(), other.data.as_ref())
	    .for_each(|unzip!(s, o)| {
		*s = *s +  *o * scale;
        });
    }
}

impl TruncatedTensor<f64> {
    pub fn exp_linear(&self) -> Result<Self, RoughError> {
        let mut result = Self::new_identity(self.context.clone());
        let depth = self.context.depth;
        let width = self.context.width;
        
        if depth >= 1 {
            let (off, size) = self.context.get_level_range(1)?;
            // We use submatrix_mut directly on the data
            result.data.as_mut().submatrix_mut(off, 0, size, 1)
                .copy_from(self.data.as_ref().submatrix(off, 0, size, 1));
        }

        let vec_increment = self.get_level(1)?;

        for k in 2..=depth {
            let (prev_off, prev_size) = self.context.get_level_range(k - 1)?;
            let (target_off, target_size) = self.context.get_level_range(k)?;
            
            let k_inv = 1.0 / (k as f64);

            // We borrow the whole data as mut once, then slice into it.
            let mut data_mut = result.data.as_mut();
            
            for i in 0..prev_size {
                // Read from the previous level
                let val_prev = data_mut[(prev_off + i, 0)];
                if val_prev == 0.0 { continue; }
                
                for j in 0..width {
                    let val_inc = vec_increment[(j, 0)];
                    // Write to the target level
                    data_mut[(target_off + i * width + j, 0)] = val_prev * val_inc * k_inv;
                }
            }
        }
        Ok(result)
    }
}
