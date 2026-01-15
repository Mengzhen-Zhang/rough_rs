use ndarray::array;
use rough_rs::kernels::LogSignatureKernel; // Update with your actual crate name

#[test]
fn test_log_kernel_symmetry() {
    let kernel = LogSignatureKernel::new(1.0, 2);
    let path_x = array![[0.0, 0.0], [1.0, 2.0], [3.0, 1.0]];
    let path_y = array![[0.1, 0.2], [0.3, 0.3], [0.6, 0.9]];

    let k_xy = kernel.compute(&path_x, &path_y).unwrap();
    let k_yx = kernel.compute(&path_y, &path_x).unwrap();

    assert!((k_xy - k_yx).abs() < 1e-12);
}

#[test]
fn test_log_kernel_area_detection() {
    // Degree 2 should distinguish between a straight line 
    // and a curved path even if they have the same start/end points.
    let kernel = LogSignatureKernel::new(1.0, 2);
    
    // Path A: Straight (0,0) -> (1,1)
    let path_a = array![[0.0, 0.0], [1.0, 1.0]];
    
    // Path B: Triangle (0,0) -> (0,1) -> (1,1)
    let path_b = array![[0.0, 0.0], [0.0, 1.0], [1.0, 1.0]];

    let k_aa = kernel.compute(&path_a, &path_a).unwrap();
    let k_ab = kernel.compute(&path_a, &path_b).unwrap();

    // The similarity of a path to itself should be higher 
    // than the similarity to a path with different curvature.
    assert!(k_aa > k_ab, "Log-kernel should distinguish area differences");
}

#[test]
fn test_log_kernel_translation_invariance() {
    let kernel = LogSignatureKernel::new(1.0, 1);
    
    let path_1 = array![[0.0, 0.0], [1.0, 1.0]];
    let path_2 = array![[10.0, 10.0], [11.0, 11.0]]; // Translated by 10

    let k1 = kernel.compute(&path_1, &path_1).unwrap();
    let k2 = kernel.compute(&path_2, &path_2).unwrap();

    // Degree 1 is just increments. Increments are identical.
    assert!((k1 - k2).abs() < 1e-12);
}
