use faer::Mat;
use rayon::prelude::*;

#[derive(Debug)]
pub struct LogSignatureKernel {
    pub sigma: f64,
    pub degree: usize,
    gamma: f64,
}

#[derive(Debug)]
pub struct PathFeatures {
    pub mat: Mat<f64>,
    pub norms: Vec<f64>,
}

impl LogSignatureKernel {
    pub fn new(sigma: f64, degree: usize) -> Self {
        Self { 
            sigma, 
            degree, 
            gamma: 1.0 / (2.0 * sigma.powi(2)) 
        }
    }

    /// Extracts features and precomputes squared L2 norms for the RBF kernel.
    pub fn precompute_features(&self, path: &Mat<f64>) -> PathFeatures {
        let feats = self.extract_features_faer(path);
        
        // Use faer's row-wise operations if preferred, but manual is fine
        let norms = (0..feats.nrows()).map(|i| {
            let row = feats.as_ref().submatrix(i, 0, 1, feats.ncols());
            let mut sum_sq = 0.0;
            for j in 0..feats.ncols() {
                let val = row[(0, j)];
                sum_sq += val * val;
            }
            sum_sq
        }).collect();

        PathFeatures { mat: feats, norms }
    }

    /// Extracts Level 1 (increments) and Level 2 (Lévy Areas) features.
    fn extract_features_faer(&self, path: &Mat<f64>) -> Mat<f64> {
        let n = path.nrows();
        let d = path.ncols();
        let area_dim = if self.degree > 1 { (d * (d - 1)) / 2 } else { 0 };
        let mut features = Mat::<f64>::zeros(n - 1, d + area_dim);

        for i in 0..n - 1 {
            // Level 1: Standard Increments
            for j in 0..d {
                features[(i, j)] = path[(i + 1, j)] - path[(i, j)];
            }

            // Level 2: Lévy Areas (Signed area between path dimensions)
            if self.degree > 1 {
                let mut cursor = d;
                for j in 0..d {
                    for k in (j + 1)..d {
                        let dj = path[(i + 1, j)] - path[(i, j)];
                        let dk = path[(i + 1, k)] - path[(i, k)];
                        let pj = path[(i, j)];
                        let pk = path[(i, k)];
                        
                        // Lévy Area formula: 0.5 * (Δj * pk - Δk * pj)
                        features[(i, cursor)] = 0.5 * (dj * pk - dk * pj);
                        cursor += 1;
                    }
                }
            }
        }
        features
    }

    /// Optimized RBF Average: K(X, Y) = (1/NM) * Σ Σ exp(-||x_i - y_j||² / 2σ²)
    pub fn fast_rbf_average(
        &self, 
        x: &PathFeatures, 
        y: &PathFeatures
    ) -> f64 {
        let n = x.mat.nrows();
        let m = y.mat.nrows();

        // Optimized GEMM: O(N*M*D)
        let dot_products = &x.mat * y.mat.transpose();

        let total_sim: f64 = (0..n).into_par_iter().map(|i| {
            let mut row_sum = 0.0;
            let xi_norm = x.norms[i];
            for j in 0..m {
                let dist_sq = (xi_norm + y.norms[j] - 2.0 * dot_products[(i, j)]).max(0.0);
                row_sum += (-dist_sq * self.gamma).exp();
            }
            row_sum
        }).sum();

        total_sim / (n * m) as f64
    }

    pub fn compute_normalized_fast(
	&self,
	feat_x: &PathFeatures,
	feat_y: &PathFeatures,
    ) -> f64 {
	// K(X, X) and K(Y, Y) provide the self-similarity "length" 
	// used to project the similarity into the [-1, 1] range.
	let k_xx = self.fast_rbf_average(feat_x, feat_x);
	let k_yy = self.fast_rbf_average(feat_y, feat_y);
	let k_xy = self.fast_rbf_average(feat_x, feat_y);

	let den = (k_xx * k_yy).sqrt();
	
	// Check for zero-variance paths to avoid division by zero
	if den < 1e-12 { 
            return 0.0; 
	}
	
	(k_xy / den).clamp(-1.0, 1.0)
    }
}
