use std::sync::Arc;
use ndarray::Array1;
use crate::algebra::tensor::{Context, TruncatedTensor};
use crate::algebra::errors::RoughError;
use serde::{Serialize, Deserialize};

/// A lightweight handle to a node in the Hall Basis arena.
/// Using u32 (4 bytes) instead of Box (8 bytes) significantly improves cache locality.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct HallId(pub u32);

/// The flat representation of a Hall Basis element.
/// No recursive Boxes here—just indices pointing back into the arena.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HallNode {
    /// A generator letter (e.g., dimension index 0, 1, 2...)
    Letter(usize),
    /// A commutator [left, right]
    Bracket {
        left: HallId,
        right: HallId,
        degree: usize, // Cached length to avoid recursive lookup
    },
}

/// The Arena container that owns all Hall Basis elements.
/// This single struct manages the memory for the entire basis.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HallBasis {
    /// Contiguous storage for all nodes. 
    /// The index in this vector corresponds to the `HallId`.
    nodes: Vec<HallNode>,
    
    /// Maps degree -> range of indices in `nodes`.
    /// E.g., degree_ranges[2] = 5..12 means nodes 5 through 11 have degree 2.
    degree_ranges: Vec<std::ops::Range<usize>>,
}

impl HallBasis {
    /// Initialize a new, empty Hall Basis arena.
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            degree_ranges: Vec::new(),
        }
    }

    /// Access a node by its ID (O(1) lookup).
    pub fn get(&self, id: HallId) -> &HallNode {
        // Safety: We assume valid IDs are generated only by this struct.
        &self.nodes[id.0 as usize]
    }

    /// Get the degree (length) of a node.
    pub fn get_degree(&self, id: HallId) -> usize {
        match self.get(id) {
            HallNode::Letter(_) => 1,
            HallNode::Bracket { degree, .. } => *degree,
        }
    }

    /// Returns the total number of basis elements (dimension of the Lie Algebra).
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Converts a specific Hall Basis element into a Tensor in the UEA.
    /// Performs the expansion: [A, B] = A*B - B*A recursively.
    pub fn to_tensor<S>(&self, id: HallId, ctx: &Arc<Context>) -> Result<TruncatedTensor<S>, RoughError>
    where 
        S: ndarray::LinalgScalar + Default + Copy + Send + Sync + From<f64> 
    {
        match self.get(id) {
            HallNode::Letter(i) => {
                let mut t = TruncatedTensor::new_zero(ctx.clone());
                // Note: Ensure `ctx` logic aligns with this. Usually level 1 starts after scalar.
                if let Ok((offset, _)) = ctx.get_level_range(1) {
                     if let Some(val) = t.data.get_mut(offset + i) {
                        *val = S::from(1.0);
                    }
                }
                Ok(t)
            }
            HallNode::Bracket { left, right, .. } => {
                let tl = self.to_tensor(*left, ctx)?;
                let tr = self.to_tensor(*right, ctx)?;
                
                // [A, B] = A*B - B*A (Lie Bracket in the Tensor Algebra)
                let lr = tl.try_multiply(&tr)?;
                let rl = tr.try_multiply(&tl)?;
                
                // Assuming Sub trait is implemented for TruncatedTensor
                Ok(lr - rl) 
            }
        }
    }

    /// Debug helper to print the bracket structure (e.g., "[1, [1, 2]]")
    pub fn to_string(&self, id: HallId) -> String {
        match self.get(id) {
            HallNode::Letter(i) => format!("{}", i + 1), // 1-based indexing for display
            HallNode::Bracket { left, right, .. } => {
                format!("[{}, {}]", self.to_string(*left), self.to_string(*right))
            }
        }
    }
}

/// The main generation algorithm, adapted for the Arena.
/// This replaces the complex `Ord` implementation with simple index comparisons.
pub fn generate_hall_basis(width: usize, max_depth: usize) -> HallBasis {
    let mut arena = HallBasis::new();
    
    // Resize the range tracker
    arena.degree_ranges = vec![0..0; max_depth + 1];

    // 1. Generate Degree 1 (Letters)
    let start_1 = 0;
    for i in 0..width {
        arena.nodes.push(HallNode::Letter(i));
    }
    arena.degree_ranges[1] = start_1..arena.nodes.len();

    // 2. Generate Higher Degrees
    for current_len in 2..=max_depth {
        let start_idx = arena.nodes.len();

        // Split current_len into i (left) + j (right)
        // Standard Hall convention: Left side is usually the larger/more complex side
        for i in 1..current_len {
            let j = current_len - i;
            
            // We iterate over existing indices in the arena
            let left_range = arena.degree_ranges[i].clone();
            let right_range = arena.degree_ranges[j].clone();

            for l_idx_usize in left_range {
                let l_id = HallId(l_idx_usize as u32);
                
                for r_idx_usize in right_range.clone() {
                    let r_id = HallId(r_idx_usize as u32);

                    // --- The Hall Conditions ---
                    
                    // Condition 1: Strict Ordering (left > right)
                    // Since we populate the arena sequentially (Length -> Lexicographical),
                    // the Arena Index *is* the Hall Order.
                    // Comparing u32 indices replaces the expensive recursive `cmp`.
                    if l_id > r_id {
                        
                        // Condition 2: Generalized Hall
                        // If left = [x, y], then we must have y <= right to avoid redundancy via Jacobi identity.
                        let condition_2 = match arena.get(l_id) {
                            HallNode::Letter(_) => true,
                            HallNode::Bracket { right: y_id, .. } => {
                                // check if y <= right
                                *y_id <= r_id 
                            }
                        };

                        if condition_2 {
                            arena.nodes.push(HallNode::Bracket {
                                left: l_id,
                                right: r_id,
                                degree: current_len,
                            });
                        }
                    }
                }
            }
        }
        arena.degree_ranges[current_len] = start_idx..arena.nodes.len();
    }

    arena
}

/// The Log-Signature representation.
/// Now holds an Arc to the HallBasis arena.
pub struct LieElement<S = f64> {
    pub context: Arc<Context>,
    pub coefficients: Array1<S>,
    /// The Basis is now the Arena itself. 
    /// The i-th coefficient corresponds to the node at `arena.nodes[i]`.
    pub basis: Arc<HallBasis>, 
}

impl<S> LieElement<S>
where S: ndarray::LinalgScalar + Default + Copy + Send + Sync + From<f64>
{
    pub fn new_zero(context: Arc<Context>) -> Self {
        // The dimension of the Lie Algebra is the total number of nodes in the Hall Basis
        // (Assuming Context has been updated to hold `lie_basis: Arc<HallBasis>`)
        let dim = context.lie_basis.len();
        
        Self {
            coefficients: Array1::from_elem(dim, S::default()),
            basis: Arc::clone(&context.lie_basis), 
            context,
        }
    }
    
    /// Helper to look up what a specific coefficient represents
    pub fn get_basis_element_name(&self, index: usize) -> String {
        let id = HallId(index as u32);
        self.basis.to_string(id)
    }
}
