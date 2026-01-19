use std::sync::Arc;
use faer::mat;
use rough_rs::algebra::tensor::{Context, TruncatedTensor};
use rough_rs::algebra::ops::SignatureOps;
use rough_rs::stream::path::{PiecewiseLinearPath, LeadLagPath, LiePath};
use rough_rs::stream::dyadic::DyadicTree;
use rough_rs::kernels::{LogSignatureKernel, SignatureKernel}; // Adjust path based on your mod.rs

#[test]
fn test_chen_identity_on_dyadic_tree() {
    // 1. Setup Context: Width 2, Depth 2
    let ctx = Arc::new(Context::try_new(2, 2).unwrap());

    // 2. Create a simple 2D path: (t, t^2) using faer
    let timestamps = vec![0.0, 0.5, 1.0];
    let values = mat![
        [0.0, 0.0],
        [0.5, 0.25],
        [1.0, 1.0]
    ];

    let path = PiecewiseLinearPath::new(ctx.clone(), timestamps, values).unwrap();

    // 3. Build a Dyadic Tree with 4 leaves
    let tree = DyadicTree::new(&path, 0.0, 1.0, 4).unwrap();

    // 4. Test Chen's Identity: Sig(0, 0.5) * Sig(0.5, 1.0) == Sig(0, 1.0)
    let sig_first_half = tree.query_indices(0, 2).unwrap();
    let sig_second_half = tree.query_indices(2, 4).unwrap();
    let sig_full_tree = tree.query_indices(0, 4).unwrap(); 

    let combined = sig_first_half.try_multiply(&sig_second_half).unwrap();

    // In faer, we check the data matrix (which is N x 1)
    for i in 0..combined.data.nrows() {
        let diff = (combined.data[(i, 0)] - sig_full_tree.data[(i, 0)]).abs();
        assert!(diff < 1e-10, "Mismatch at index {}: {}", i, diff);
    }
}

#[test]
fn test_lead_lag_signature_area() {
    let ctx_2d = Arc::new(Context::try_new(2, 2).unwrap()); 
    let timestamps = vec![0.0, 1.0, 2.0];
    let values_1d = mat![[1.0], [4.0], [2.0]]; 

    let ll_path = LeadLagPath::from_data(ctx_2d.clone(), timestamps, values_1d).unwrap();
    let sig = ll_path.signature(0.0, 2.0).unwrap();

    // Level 1: [Lead increment, Lag increment]
    let (off1, _) = ctx_2d.get_level_range(1).unwrap();
    assert!((sig.data[(off1, 0)] - 1.0).abs() < 1e-10);
    assert!((sig.data[(off1 + 1, 0)] - 1.0).abs() < 1e-10);

    // Level 2: [1,1], [1,2], [2,1], [2,2]
    // The cross term [1,2] - [2,1] is the Lévy Area
    let (off2, _) = ctx_2d.get_level_range(2).unwrap();
    let area = sig.data[(off2 + 1, 0)] - sig.data[(off2 + 2, 0)]; 
    assert!(area.abs() > 0.0, "Lead-lag area should be non-zero for zig-zag path"); 
}

#[test]
fn test_log_signature_nilpotency() {
    let ctx = Arc::new(Context::try_new(2, 3).unwrap());
    let delta = [0.5, -0.2];
    
    let mut t = TruncatedTensor::new_zero(ctx.clone());
    let (off, _) = ctx.get_level_range(1).unwrap();
    t.data[(off, 0)] = delta[0];
    t.data[(off + 1, 0)] = delta[1];

    // Testing optimized exp_linear we built earlier
    let e = t.exp_linear().unwrap();
    let log_e = e.log().unwrap();

    for i in 0..t.data.nrows() {
        assert!((t.data[(i, 0)] - log_e.data[(i, 0)]).abs() < 1e-10);
    }
}

#[test]
fn test_signature_kernel_identity() {
    let kernel = SignatureKernel::new(1.0);
    let path_x = mat![
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0]
    ];
    
    // Similarity of a path with itself should be positive and significant
    let k_xx = kernel.compute(&path_x, &path_x).unwrap();
    assert!(k_xx > 1.0); 

    // Normalized kernel of path with itself must be 1.0
    let k_xx_norm = kernel.compute_normalized(&path_x, &path_x).unwrap();
    assert!((k_xx_norm - 1.0).abs() < 1e-10);
}

#[test]
fn test_log_signature_kernel_features() {
    let kernel = LogSignatureKernel::new(1.0, 2); // Degree 2 to include area
    
    // A 2D unit square path
    let path = mat![
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0]
    ];

    let features = kernel.precompute_features(&path);
    
    // Path has 3 points -> 2 increments (rows)
    assert_eq!(features.mat.nrows(), 2);
    
    // Dim 2, Degree 2: features are [dx, dy, area_xy] -> 3 columns
    assert_eq!(features.mat.ncols(), 3);

    // First increment: dx=1, dy=0. Area contribution should be 0.5 * (1*0 - 0*0) = 0
    assert_eq!(features.mat[(0, 0)], 1.0);
    assert_eq!(features.mat[(0, 1)], 0.0);
    assert_eq!(features.mat[(0, 2)], 0.0);

    // Second increment: dx=0, dy=1. 
    // From point (1,0) to (1,1). Area = 0.5 * (dx * y_start - dy * x_start)
    // Area = 0.5 * (0.0 * 0.0 - 1.0 * 1.0) = -0.5
    assert_eq!(features.mat[(1, 2)], -0.5);
    
    // Norms should be precomputed correctly: 1^2 + 0^2 + 0^2 = 1.0
    assert!((features.norms[0] - 1.0).abs() < 1e-10);
}

#[test]
fn test_log_signature_kernel_similarity() {
    let kernel = LogSignatureKernel::new(1.0, 2);
    
    let path_a = mat![[0.0, 0.0], [1.0, 1.0]];
    let path_b = mat![[0.0, 0.0], [1.1, 1.1]]; // Very similar to A
    let path_c = mat![[0.0, 0.0], [-1.0, -1.0]]; // Opposite direction
    
    let feat_a = kernel.precompute_features(&path_a);
    let feat_b = kernel.precompute_features(&path_b);
    let feat_c = kernel.precompute_features(&path_c);
    
    let sim_ab = kernel.compute_normalized_fast(&feat_a, &feat_b);
    let sim_ac = kernel.compute_normalized_fast(&feat_a, &feat_c);
    
    // Identical paths have max similarity
    let sim_aa = kernel.compute_normalized_fast(&feat_a, &feat_a);
    assert!((sim_aa - 1.0).abs() < 1e-10);
    
    // Close paths should have high similarity (> 0.9)
    assert!(sim_ab > 0.9);
    
    // Divergent paths should have lower similarity
    assert!(sim_ac < sim_ab);
}

#[test]
fn test_kernel_symmetry_and_parallelism() {
    let kernel = LogSignatureKernel::new(0.5, 2);
    
    // Generate two random-ish paths
    let path_x = mat![[0.1, 0.2], [0.4, 0.8], [0.3, 0.9]];
    let path_y = mat![[0.9, 0.1], [0.2, 0.3], [0.5, 0.5]];
    
    let feat_x = kernel.precompute_features(&path_x);
    let feat_y = kernel.precompute_features(&path_y);
    
    // Test that K(X, Y) == K(Y, X)
    let k_xy = kernel.fast_rbf_average(&feat_x, &feat_y);
    let k_yx = kernel.fast_rbf_average(&feat_y, &feat_x);
    
    assert!((k_xy - k_yx).abs() < 1e-12);
}

#[test]
fn test_signature_on_lissajous_curve() {
    let ctx = Arc::new(Context::try_new(2, 3).unwrap());
    
    // Change to x = sin(t), y = cos(t) -> This is a Circle
    // A circle has a very clear, non-zero area (PI * r^2)
    let n = 100;
    let mut values = faer::Mat::<f64>::zeros(n, 2);
    let mut timestamps = Vec::with_capacity(n);
    
    for i in 0..n {
        let t = (i as f64 / (n - 1) as f64) * 2.0 * std::f64::consts::PI;
        timestamps.push(i as f64);
        values[(i, 0)] = t.sin(); // x
        values[(i, 1)] = t.cos(); // y
    }

    let path = PiecewiseLinearPath::new(ctx.clone(), timestamps, values).unwrap();
    let sig = path.signature(0.0, (n-1) as f64).unwrap();

    // Level 1: Should be zero (starts and ends at the same point)
    let (off1, _) = ctx.get_level_range(1).unwrap();
    assert!(sig.data[(off1, 0)].abs() < 1e-10);
    assert!(sig.data[(off1 + 1, 0)].abs() < 1e-10);

    // Level 2: Lévy Area of a unit circle should be 2 * Area
    // The signature area term [1,2] - [2,1] corresponds to 2 * signed area
    let (off2, _) = ctx.get_level_range(2).unwrap();
    let area_term = sig.data[(off2 + 1, 0)] - sig.data[(off2 + 2, 0)];
    
    // Mathematically for a unit circle, this should be 2 * PI (approx 6.28)
    // because it's the integral of xdy - ydx
    assert!((area_term.abs() - 2.0 * std::f64::consts::PI).abs() < 0.1);
}

#[test]
fn test_kernel_similarity_on_noisy_paths() {
    let kernel = LogSignatureKernel::new(1.0, 2);
    
    // Path A: A straight line with noise
    // Path B: The same straight line with different noise
    let n = 20;
    let mut path_a = faer::Mat::<f64>::zeros(n, 2);
    let mut path_b = faer::Mat::<f64>::zeros(n, 2);
    
    for i in 0..n {
        let t = i as f64 / n as f64;
        let noise_a = (t * 100.0).sin() * 0.05;
        let noise_b = (t * 100.0).cos() * 0.05;
        
        path_a[(i, 0)] = t; path_a[(i, 1)] = t + noise_a;
        path_b[(i, 0)] = t; path_b[(i, 1)] = t + noise_b;
    }

    let feat_a = kernel.precompute_features(&path_a);
    let feat_b = kernel.precompute_features(&path_b);
    
    let similarity = kernel.compute_normalized_fast(&feat_a, &feat_b);
    
    // They should be highly similar because the "trend" (Level 1) dominates the noise
    assert!(similarity > 0.95);
}

#[test]
fn test_dyadic_tree_invisibility_property() {
    let ctx = Arc::new(Context::try_new(2, 2).unwrap());
    
    // Path: move to (1,1) then move BACK to (0,0)
    let timestamps = vec![0.0, 1.0, 2.0];
    let values = mat![
        [0.0, 0.0],
        [1.0, 1.0],
        [0.0, 0.0]
    ];
    
    let path = PiecewiseLinearPath::new(ctx.clone(), timestamps, values).unwrap();
    let tree = DyadicTree::new(&path, 0.0, 2.0, 4).unwrap();
    
    let sig_full = tree.query_indices(0, 4).unwrap();
    
    // The total signature of a path that retraces its steps is the identity (1, 0, 0...)
    assert!((sig_full.data[(0, 0)] - 1.0).abs() < 1e-10);
    
    let (off1, len1) = ctx.get_level_range(1).unwrap();
    for i in 0..len1 {
        assert!(sig_full.data[(off1 + i, 0)].abs() < 1e-10);
    }
}

#[test]
fn test_signature_figure_eight_higher_orders() {
    let ctx = Arc::new(Context::try_new(2, 3).unwrap()); 
    
    // x = sin(t), y = sin(2t) -> Figure Eight
    let n = 100;
    let mut values = faer::Mat::<f64>::zeros(n, 2);
    let mut timestamps = Vec::with_capacity(n);
    
    for i in 0..n {
        let t = (i as f64 / (n - 1) as f64) * 2.0 * std::f64::consts::PI;
        timestamps.push(i as f64);
        values[(i, 0)] = t.sin();
        values[(i, 1)] = (2.0 * t).sin();
    }

    let path = PiecewiseLinearPath::new(ctx.clone(), timestamps, values).unwrap();
    let sig = path.signature(0.0, (n-1) as f64).unwrap();

    // 1. Level 2 (Area) should be near zero (Net area of figure-8 cancels)
    let (off2, len2) = ctx.get_level_range(2).unwrap();
    let area_term = sig.data[(off2 + 1, 0)] - sig.data[(off2 + 2, 0)];
    assert!(area_term.abs() < 1e-8, "Area should cancel for figure-8");

    // 2. Level 3 should be non-zero
    // These terms capture the 'skewness' and the way the path bends 
    // differently in the first half vs the second half.
    let (off3, len3) = ctx.get_level_range(3).unwrap();
    let mut l3_norm_sq = 0.0;
    for i in 0..len3 {
        l3_norm_sq += sig.data[(off3 + i, 0)].powi(2);
    }
    
    assert!(l3_norm_sq > 0.1, "Higher order terms should capture path complexity");
}
