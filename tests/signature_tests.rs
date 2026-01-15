use std::sync::Arc;
use ndarray::{array, Array1, Array2};
use rough_rs::algebra::{Context, TruncatedTensor, SignatureOps};
use rough_rs::stream::path::{PiecewiseLinearPath, LeadLagPath, LiePath};
use rough_rs::stream::dyadic::DyadicTree;
use num_traits::Float;

#[test]
fn test_chen_identity_on_dyadic_tree() {
    // 1. Setup Context: Width 2, Depth 2
    let ctx = Arc::new(Context::try_new(2, 2).unwrap());

    // 2. Create a simple 2D path: (t, t^2)
    let timestamps = Array1::from_vec(vec![0.0, 0.5, 1.0]);
    let values = array![
        [0.0, 0.0],
        [0.5, 0.25],
        [1.0, 1.0]
    ];

    let path = PiecewiseLinearPath::new(ctx.clone(), timestamps, values).unwrap();

    // 3. Build a Dyadic Tree with 4 leaves (resolution)
    let tree = DyadicTree::new(&path, 0.0, 1.0, 4).unwrap();

    // 4. Test Chen's Identity: Sig(0, 0.5) * Sig(0.5, 1.0) == Sig(0, 1.0)
    let sig_first_half = tree.query_indices(0, 2).unwrap();
    let sig_second_half = tree.query_indices(2, 4).unwrap();
    let sig_full_tree = tree.query_indices(0, 4).unwrap(); // Root query

    let combined = sig_first_half.try_multiply(&sig_second_half).unwrap();

    // Check level 1 and level 2 coefficients
    for i in 0..combined.data.len() {
        assert!((combined.data[i] - sig_full_tree.data[i]).abs() < 1e-10);
    }
}

#[test]
fn test_lead_lag_signature_area() {
    // Lead-Lag on a 1D path allows us to capture its "Lévy Area" (Quadratic Variation)
    // For a 1D path, the standard signature has 0 area. 
    // But the Lead-Lag signature's [1,2] component should be non-zero.
    
    let ctx_2d = Arc::new(Context::try_new(2, 2).unwrap()); // 2D because Lead + Lag
    let timestamps = Array1::from_vec(vec![0.0, 1.0, 2.0]);
    let values_1d = array![[1.0], [4.0], [2.0]]; // A simple 1D zig-zag

    let ll_path = LeadLagPath::from_data(ctx_2d.clone(), timestamps, values_1d).unwrap();
    let sig = ll_path.signature(0.0, 2.0).unwrap();

    // Level 1: [Lead increment, Lag increment]
    // Total increment is 2.0 - 1.0 = 1.0 for both.
    let (off1, _) = ctx_2d.get_level_range(1).unwrap();
    assert!((sig.data[off1] - 1.0).abs() < 1e-10);
    assert!((sig.data[off1 + 1] - 1.0).abs() < 1e-10);

    // Level 2: The cross term [1,2] - [2,1] represents the area 
    // between lead and lag, which correlates to the path's variation.
    let (off2, _) = ctx_2d.get_level_range(2).unwrap();
    let area = sig.data[off2 + 1] - sig.data[off2 + 2]; // Index [1,2] - [2,1]
    assert!(area.abs() > 0.0); 
}

#[test]
fn test_log_signature_nilpotency() {
    let ctx = Arc::new(Context::try_new(2, 3).unwrap());
    let delta = array![0.5, -0.2];
    
    let mut t = TruncatedTensor::new_zero(ctx.clone());
    let (off, _) = ctx.get_level_range(1).unwrap();
    t.data[off] = delta[0];
    t.data[off + 1] = delta[1];

    // For a single increment X, log(exp(X)) == X
    let e = t.exp().unwrap();
    let log_e = e.log().unwrap();

    for i in 0..t.data.len() {
        assert!((t.data[i] - log_e.data[i]).abs() < 1e-10);
    }
}
