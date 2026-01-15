use ndarray::{array, Array2};
use num_traits::Float;
use rough_rs::kernels::SignatureKernel; // Update with your actual crate name

#[test]
fn test_symmetry() {
    let kernel = SignatureKernel::new(1.0);
    let path_x = array![[0.0, 0.0], [1.0, 0.5], [0.5, 1.0]];
    let path_y = array![[0.1, 0.2], [0.3, 0.3], [0.6, 0.9]];

    let k_xy = kernel.compute(&path_x, &path_y).unwrap();
    let k_yx = kernel.compute(&path_y, &path_x).unwrap();

    assert!((k_xy - k_yx).abs() < 1e-12);
}

#[test]
fn test_small_step_convergence() {
    let kernel = SignatureKernel::new(1.0);
    let path_x = array![[0.0, 0.0], [0.01, 0.01]];
    let path_y = array![[0.0, 0.0], [0.01, 0.00]];

    let k_val = kernel.compute(&path_x, &path_y).unwrap();
    // Theoretical for single segment: exp(<dx, dy>)
    let dot = 0.01 * 0.01;
    let expected = dot.exp();
    
    assert!((k_val - expected).abs() < 1e-12);
}

#[test]
fn test_normalization_bounds() {
    let kernel = SignatureKernel::new(1.0);
    let path_x = array![[0.0, 0.0], [1.0, 2.0], [3.0, 1.0]];
    let path_y = array![[0.0, 1.0], [5.0, 5.0]];

    let k_norm = kernel.compute_normalized(&path_x, &path_y).unwrap();
    
    // Check that it's strictly within [-1, 1]
    assert!(k_norm <= 1.0, "K_norm was {}", k_norm);
    assert!(k_norm >= -1.0, "K_norm was {}", k_norm);
}

#[test]
fn test_positive_definiteness() {
    let kernel = SignatureKernel::new(1.0);
    let path_x = array![[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]];
    
    let k_xx = kernel.compute(&path_x, &path_x).unwrap();
    assert!(k_xx > 0.0, "Kernel of a non-trivial path must be positive");
}
