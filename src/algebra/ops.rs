use faer::{unzip, zip};
use crate::algebra::tensor::TruncatedTensor;
use crate::algebra::errors::RoughError;

pub trait SignatureOps: Sized {
    fn exp(&self) -> Result<Self, RoughError>;
    fn log(&self) -> Result<Self, RoughError>;
    fn antipode(&self) -> Self;
}

impl SignatureOps for TruncatedTensor<f64>
{
    fn exp(&self) -> Result<Self, RoughError> {
        let depth = self.context.depth;
        let x_0 = self.data[(0, 0)];

        let mut x_nil = self.clone();
        x_nil.data[(0, 0)] = 0.0;

        let mut result = Self::new_identity(self.context.clone());
        let mut current_term = Self::new_identity(self.context.clone());

        for k in 1..=depth {
            current_term = current_term.try_multiply(&x_nil)?;
            
            let k_inv = 1.0 / k as f64;
            // Scaling in-place using the zip! pattern
            zip!(current_term.data.as_mut()).for_each(|unzip!(x)| {
                *x = *x * k_inv;
            });
            
            result.add_scaled_assign(&current_term, 1.0);
        }

        // x_0.exp() comes from faer::ComplexField (inherited by RealField)
        if x_0 != 0.0 {
            let exp_val = x_0.exp();
            zip!(result.data.as_mut()).for_each(|unzip!(x)| {
                *x = *x * exp_val;
            });
        }

        Ok(result)
    }

    fn log(&self) -> Result<Self, RoughError> {
        let depth = self.context.depth;
        let x_0 = self.data[(0, 0)];

        // RealField provides comparison and zero
        if x_0 <= 0.0 {
            return Err(RoughError::InvalidIndex); 
        }

        let mut x_shifted = self.clone();
        let inv_x0 = 1.0 / x_0;
        
        zip!(x_shifted.data.as_mut()).for_each(|unzip!(x)| {
            *x = *x * inv_x0;
        });
        x_shifted.data[(0, 0)] = 0.0; 

        let mut result = Self::new_zero(self.context.clone());
        let mut current_power = Self::new_identity(self.context.clone());

        for k in 1..=depth {
            current_power = current_power.try_multiply(&x_shifted)?;
            
            let sign = if k % 2 == 0 { -1.0 } else { 1.0 };
            let scale = sign / k as f64;
            
            result.add_scaled_assign(&current_power, scale);
        }

        // x_0.ln() comes from faer::ComplexField
        result.data[(0, 0)] = result.data[(0, 0)] + x_0.ln();
        Ok(result)
    }

    fn antipode(&self) -> Self {
        let mut result = Self::new_zero(self.context.clone());
        let width = self.context.width;

        for k in 0..=self.context.depth {
            let (offset, size) = self.context.get_level_range(k).unwrap();
            let source_level = self.data.as_ref().submatrix(offset, 0, size, 1);
            let mut target_level = result.data.as_mut().submatrix_mut(offset, 0, size, 1);

            let scale = if k % 2 == 0 { 1.0 } else { -1.0 };

            // We can iterate through the level and apply reversal + scaling
            for idx in 0..size {
                let reversed_idx = reverse_word_index(idx, k, width);
                target_level[(reversed_idx, 0)] = source_level[(idx, 0)] * scale;
            }
        }
        result
    }
}

/// Computes the index of the reversed word in O(length) time without allocations.
pub fn reverse_word_index(index: usize, length: usize, width: usize) -> usize {
    if length <= 1 {
        return index;
    }

    let mut old_idx = index;
    let mut new_idx = 0;
    let mut power_of_width = width.pow((length - 1) as u32);
    let mut current_weight = 1;

    for _ in 0..length {
        let digit = old_idx / power_of_width;
        new_idx += digit * current_weight;
        
        old_idx %= power_of_width;
        power_of_width /= width;
        current_weight *= width;
    }

    new_idx
}
