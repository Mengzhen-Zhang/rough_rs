use std::ops::{Add, Sub};
use ndarray::{Zip, s};
use num_traits::Float;
use crate::algebra::tensor::TruncatedTensor;
use crate::algebra::errors::RoughError;

pub trait SignatureOps: Sized {
    fn exp(&self) -> Result<Self, RoughError>;
    fn log(&self) -> Result<Self, RoughError>;
    fn antipode(&self) -> Self;
}

impl<S> SignatureOps for TruncatedTensor<S>
where
    S: ndarray::LinalgScalar + Default + Copy + Send + Sync + From<f64> + Float,
{
    fn exp(&self) -> Result<Self, RoughError> {
        let depth = self.context.depth;
        let x_0 = self.data[0];

        let mut x_nil = self.clone();
        if let Some(val) = x_nil.data.get_mut(0) {
            *val = S::zero();
        }

        let mut result = Self::new_identity(self.context.clone());
        let mut current_term = Self::new_identity(self.context.clone());

        for k in 1..=depth {
            let next_term = current_term.try_multiply(&x_nil)?;
            current_term = next_term;
            
            let k_inv = <S as From<f64>>::from(1.0 / k as f64);
            current_term.scale_assign(k_inv);
            
            Zip::from(&mut result.data)
                .and(&current_term.data)
                .for_each(|r, &c| *r = *r + c);
        }

        if x_0 != S::zero() {
            result.scale_assign(x_0.exp());
        }

        Ok(result)
    }

    fn log(&self) -> Result<Self, RoughError> {
        let depth = self.context.depth;
        let x_0 = self.data[0];

        if x_0 <= S::zero() {
            return Err(RoughError::InvalidIndex); 
        }

        let mut x_shifted = self.clone();
        x_shifted.scale_assign(S::one() / x_0);
        if let Some(val) = x_shifted.data.get_mut(0) {
            *val = S::zero();
        }

        let mut result = Self::new_zero(self.context.clone());
        let mut current_power = Self::new_identity(self.context.clone());

        for k in 1..=depth {
            current_power = current_power.try_multiply(&x_shifted)?;
            
            let sign = if k % 2 == 0 { -1.0 } else { 1.0 };
            let scale = <S as From<f64>>::from(sign / k as f64);
            
            Zip::from(&mut result.data)
                .and(&current_power.data)
                .for_each(|r, &c| *r = *r + (c * scale));
        }

        if let Some(val) = result.data.get_mut(0) {
            *val = *val + x_0.ln();
        }

        Ok(result)
    }

    /// Computes the Antipode: S(a_1 ⊗ ... ⊗ a_k) = (-1)^k (a_k ⊗ ... ⊗ a_1)
    /// This corresponds to path reversal.
    fn antipode(&self) -> Self {
        let mut result = Self::new_zero(self.context.clone());
        let width = self.context.width;

        for k in 0..=self.context.depth {
            let (offset, size) = self.context.get_level_range(k).unwrap();
            let source_level = self.data.slice(s![offset..offset + size]);
            let mut target_level = result.data.slice_mut(s![offset..offset + size]);

            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            let scale = <S as From<f64>>::from(sign);

            // Level 0 and 1 don't need word reversal, only sign scaling
            if k <= 1 {
                Zip::from(&mut target_level)
                    .and(&source_level)
                    .for_each(|t, &s| *t = s * scale);
            } else {
                // For k > 1, we must reverse the order of indices in the word
                // source index (i1, i2... ik) -> target index (ik... i2, i1)
                for idx in 0..size {
                    let reversed_idx = reverse_word_index(idx, k, width);
                    target_level[reversed_idx] = source_level[idx] * scale;
                }
            }
        }
        result
    }
}

pub trait Shuffle: Sized {
    fn shuffle(&self, other: &Self) -> Result<Self, RoughError>;
}

impl<S> Shuffle for TruncatedTensor<S>
where
    S: ndarray::LinalgScalar + Default + Copy + Send + Sync + From<f64> + Eq
{
    /// Computes the Shuffle Product (ш).
    /// Uses the recursive definition: (au ш bv) = a(u ш bv) + b(au ш v)
    fn shuffle(&self, other: &Self) -> Result<Self, RoughError> {
        if self.context != other.context {
            return Err(RoughError::DimensionMismatch {
                expected: self.context.width,
                found: other.context.width,
            });
        }

        let mut result = Self::new_zero(self.context.clone());
        let depth = self.context.depth;
        let width = self.context.width;

        // Level-by-level shuffle
        for len_lhs in 0..=depth {
            for len_rhs in 0..=(depth - len_lhs) {
                let lhs_data = self.get_level(len_lhs)?;
                let rhs_data = other.get_level(len_rhs)?;
                
                let target_len = len_lhs + len_rhs;
                let (offset, _) = self.context.get_level_range(target_len)?;
                
                // We iterate over every possible word combination
                for i in 0..lhs_data.len() {
                    for j in 0..rhs_data.len() {
                        let coeff = lhs_data[i] * rhs_data[j];
                        if coeff == S::zero() { continue; }

                        // Compute all shuffles of word i (len_lhs) and word j (len_rhs)
                        // This is a combinatorial step.
                        add_shuffles_to_tensor(
                            i, len_lhs, 
                            j, len_rhs, 
                            coeff, 
                            &mut result.data.slice_mut(s![offset..]), 
                            width
                        );
                    }
                }
            }
        }
        Ok(result)
    }
}

// --- Internal Helpers ---

/// Reverses the index of a word in a flat array representation.
/// E.g., for width 2, length 2: Word (0,1) index 1 -> Word (1,0) index 2
fn reverse_word_index(mut index: usize, length: usize, width: usize) -> usize {
    let mut reversed = 0;
    let mut temp_idx = index;
    let mut power = width.pow(length as u32 - 1);
    let mut current_place = 1;

    for _ in 0..length {
        let digit = temp_idx / power;
        reversed += digit * current_place;
        temp_idx %= power;
        power /= width;
        current_place *= width;
    }
    reversed
}

/// Combinatorially adds the shuffle of two words to the target tensor slice
fn add_shuffles_to_tensor<S>(
    word_a: usize, len_a: usize,
    word_b: usize, len_b: usize,
    coeff: S,
    target_slice: &mut ndarray::ArrayViewMut1<S>,
    width: usize
) where S: ndarray::LinalgScalar {
    // We convert indices to digit-vectors (words)
    let mut a = vec![0; len_a];
    let mut temp_a = word_a;
    for k in (0..len_a).rev() {
        a[k] = temp_a % width;
        temp_a /= width;
    }

    let mut b = vec![0; len_b];
    let mut temp_b = word_b;
    for k in (0..len_b).rev() {
        b[k] = temp_b % width;
        temp_b /= width;
    }

    // Recursive shuffle of the two sequences
    fn recurse_shuffle<S>(
        res: &mut Vec<usize>, 
        a: &[usize], b: &[usize], 
        coeff: S, 
        target: &mut ndarray::ArrayViewMut1<S>, 
        width: usize
    ) where S: ndarray::LinalgScalar {
        if a.is_empty() && b.is_empty() {
            let mut final_idx = 0;
	    for digit in res.iter().copied() {
                final_idx = final_idx * width + digit;
            }
            target[final_idx] = target[final_idx] + coeff;
            return;
        }
        if !a.is_empty() {
            res.push(a[0]);
            recurse_shuffle(res, &a[1..], b, coeff, target, width);
            res.pop();
        }
        if !b.is_empty() {
            res.push(b[0]);
            recurse_shuffle(res, a, &b[1..], coeff, target, width);
            res.pop();
        }
    }

    let mut buffer = Vec::with_capacity(len_a + len_b);
    recurse_shuffle(&mut buffer, &a, &b, coeff, target_slice, width);
}

// --- Standard Math Operator Overloads ---

impl<S> Add for TruncatedTensor<S>
where S: ndarray::LinalgScalar + Default + Copy + Send + Sync + From<f64>
{
    type Output = Self;
    fn add(mut self, rhs: Self) -> Self::Output {
        Zip::from(&mut self.data).and(&rhs.data).for_each(|a, &b| *a = *a + b);
        self
    }
}

impl<S> Sub for TruncatedTensor<S>
where S: ndarray::LinalgScalar + Default + Copy + Send + Sync + From<f64>
{
    type Output = Self;
    fn sub(mut self, rhs: Self) -> Self::Output {
        Zip::from(&mut self.data).and(&rhs.data).for_each(|a, &b| *a = *a - b);
        self
    }
}

impl<S> TruncatedTensor<S> 
where S: ndarray::LinalgScalar + Default + Copy + Send + Sync + From<f64>
{
    pub fn scale_assign(&mut self, rhs: S) {
        Zip::from(&mut self.data).for_each(|x| *x = *x * rhs);
    }
}
