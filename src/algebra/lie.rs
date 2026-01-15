use std::sync::Arc;
use ndarray::Array1;
use crate::algebra::tensor::{Context, TruncatedTensor};
use crate::algebra::errors::RoughError;

/// A Hall Word is a basis element of the Free Lie Algebra.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HallWord {
    Letter(usize),
    Commutator {
        left_idx: usize,
        right_idx: usize,
        left: Box<HallWord>,
        right: Box<HallWord>,
        length: usize,
    },
}

/// We implement PartialOrd and Ord based on (length, then lexicographical/index order)
impl PartialOrd for HallWord {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HallWord {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        let len_cmp = self.length().cmp(&other.length());
        if len_cmp != std::cmp::Ordering::Equal {
            return len_cmp;
        }
        match (self, other) {
            (HallWord::Letter(a), HallWord::Letter(b)) => a.cmp(b),
            (HallWord::Commutator { left_idx: l1, right_idx: r1, .. }, 
             HallWord::Commutator { left_idx: l2, right_idx: r2, .. }) => {
                l1.cmp(l2).then(r1.cmp(r2))
            },
            (HallWord::Letter(_), HallWord::Commutator { .. }) => std::cmp::Ordering::Less,
            (HallWord::Commutator { .. }, HallWord::Letter(_)) => std::cmp::Ordering::Greater,
        }
    }
}

impl HallWord {
    pub fn length(&self) -> usize {
        match self {
            HallWord::Letter(_) => 1,
            HallWord::Commutator { length, .. } => *length,
        }
    }

    pub fn to_tensor<S>(&self, ctx: &Arc<Context>) -> Result<TruncatedTensor<S>, RoughError>
    where S: ndarray::LinalgScalar + Default + Copy + Send + Sync + From<f64> 
    {
        match self {
            HallWord::Letter(i) => {
                let mut t = TruncatedTensor::new_zero(ctx.clone());
                let (offset, _) = ctx.get_level_range(1)?;
                if let Some(val) = t.data.get_mut(offset + i) {
                    *val = S::from(1.0);
                }
                Ok(t)
            }
            HallWord::Commutator { left, right, .. } => {
                let tl = left.to_tensor(ctx)?;
                let tr = right.to_tensor(ctx)?;
                let lr = tl.try_multiply(&tr)?;
                let rl = tr.try_multiply(&tl)?;
                Ok(lr - rl)
            }
        }
    }
}

/// The main generation algorithm for the Hall Basis
pub fn generate_hall_basis(width: usize, max_depth: usize) -> Vec<HallWord> {
    let mut basis: Vec<HallWord> = Vec::new();
    let mut length_map: Vec<std::ops::Range<usize>> = vec![0..0; max_depth + 1];

    // Length 1: Generators
    let start_1 = 0;
    for i in 0..width {
        basis.push(HallWord::Letter(i));
    }
    length_map[1] = start_1..basis.len();

    // Generate words of length 2 up to max_depth
    for current_len in 2..=max_depth {
        let start_idx = basis.len();
        
        // Split current_len into i (left) and j (right) where i + j = current_len
        // In Hall basis, we need i > j or i >= j depending on conventions, 
        // but since [A, B] requires A > B, the left length i is usually >= right length j.
        for i in 1..current_len {
            let j = current_len - i;
            
            let left_range = length_map[i].clone();
            let right_range = length_map[j].clone();

            for l_idx in left_range {
                for r_idx in right_range.clone() {
                    let left_word = &basis[l_idx];
                    let right_word = &basis[r_idx];

                    // Condition 1: A > B
                    if left_word > right_word {
                        // Condition 2: If A = [X, Y], then Y <= B
                        let condition_2 = match left_word {
                            HallWord::Letter(_) => true,
                            HallWord::Commutator { right_idx: y_idx, .. } => {
                                let y_word = &basis[*y_idx];
                                y_word <= right_word
                            }
                        };

                        if condition_2 {
                            basis.push(HallWord::Commutator {
                                left_idx: l_idx,
                                right_idx: r_idx,
                                left: Box::new(left_word.clone()),
                                right: Box::new(right_word.clone()),
                                length: current_len,
                            });
                        }
                    }
                }
            }
        }
        length_map[current_len] = start_idx..basis.len();
    }
    basis
}

pub struct LieElement<S = f64> {
    pub context: Arc<Context>,
    pub coefficients: Array1<S>,
    pub basis: Arc<Vec<HallWord>>,
}

impl<S> LieElement<S>
where S: ndarray::LinalgScalar + Default + Copy + Send + Sync + From<f64>
{
    pub fn new_zero(context: Arc<Context>) -> Self {
        let dim = context.lie_basis.len();
        
        Self {
            coefficients: Array1::from_elem(dim, S::default()),
            basis: Arc::clone(&context.lie_basis), // Share the reference
            context,
        }
    }
}
