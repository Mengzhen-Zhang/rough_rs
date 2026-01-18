use ndarray::{Array1, Array2, Axis, s};
// use ndarray_linalg::Dot; // Explicit BLAS-backed dot traits
use rayon::prelude::*;
use crate::algebra::errors::RoughError;

#[derive(Debug)]
pub struct LogSignatureKernel {
    pub sigma: f64,
    pub degree: usize,
    gamma: f64,
}

impl LogSignatureKernel {
    pub fn new(sigma: f64, degree: usize) -> Self {
        Self { 
            sigma, 
            degree, 
            gamma: 1.0 / (2.0 * sigma.powi(2)) 
        }
    }

    pub fn precompute_features(&self, path: &Array2<f64>) -> (Array2<f64>, Array1<f64>) {
        let feats = self.extract_features_vectorized(path);
        
        // Use ndarray-linalg's optimized Dot trait for row-wise norm calculation
        // ||x||^2 is effectively row.dot(row)
        let norms = feats.map_axis(Axis(1), |row| row.dot(&row));
        
        (feats, norms)
    }

    fn extract_features_vectorized(&self, path: &Array2<f64>) -> Array2<f64> {
        let n = path.nrows();
        let d = path.ncols();
        let area_dim = if self.degree > 1 { (d * (d - 1)) / 2 } else { 0 };
        let mut features = Array2::<f64>::zeros((n - 1, d + area_dim));

        let p_start = path.slice(s![0..n-1, ..]);
        let p_end = path.slice(s![1..n, ..]);
        let delta = &p_end - &p_start;

        features.slice_mut(s![.., 0..d]).assign(&delta);

        if self.degree > 1 {
            let mut cursor = d;
            for j in 0..d {
                for k in (j + 1)..d {
                    let area_col = 0.5 * (&delta.column(j) * &p_start.column(k) 
                                        - &delta.column(k) * &p_start.column(j));
                    features.column_mut(cursor).assign(&area_col);
                    cursor += 1;
                }
            }
        }
        features
    }

    /// Parallelized RBF using OpenBLAS via ndarray-linalg
    pub fn fast_rbf_average(
        &self, 
        x: &Array2<f64>, x_norms: &Array1<f64>, 
        y: &Array2<f64>, y_norms: &Array1<f64>
    ) -> f64 {
        let n = x.nrows();
        let m = y.nrows();

        // ndarray-linalg ensures this .dot() hits cblas_dgemm directly
        // Identity: ||x - y||^2 = ||x||^2 + ||y||^2 - 2xy'
        let dot_products = x.dot(&y.t());

        // Process the exponential and summation in parallel across all cores
        let total_sim: f64 = dot_products
            .indexed_iter()
            .par_bridge() 
            .map(|((i, j), &dot_ij)| {
                let dist_sq = x_norms[i] + y_norms[j] - 2.0 * dot_ij;
                // High-performance exponential
                (-dist_sq * self.gamma).exp()
            })
            .sum();

        total_sim / (n * m) as f64
    }

    pub fn compute_normalized_fast(
        &self,
        feat_x: &(Array2<f64>, Array1<f64>),
        feat_y: &(Array2<f64>, Array1<f64>),
    ) -> f64 {
        let k_xx = self.fast_rbf_average(&feat_x.0, &feat_x.1, &feat_x.0, &feat_x.1);
        let k_yy = self.fast_rbf_average(&feat_y.0, &feat_y.1, &feat_y.0, &feat_y.1);
        let k_xy = self.fast_rbf_average(&feat_x.0, &feat_x.1, &feat_y.0, &feat_y.1);

        let den = (k_xx * k_yy).sqrt();
        if den < 1e-12 { return 0.0; }
        (k_xy / den).clamp(-1.0, 1.0)
    }
}
