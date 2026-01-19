use faer::Mat;
use rayon::prelude::*;
use crate::algebra::errors::RoughError;

pub struct SignatureKernel {
    pub sigma: f64,
}

impl SignatureKernel {
    pub fn new(sigma: f64) -> Self {
        Self { sigma }
    }

    /// Computes the Signature Kernel K(X, Y) using the PDE discrete update.
    pub fn compute(&self, path_x: &Mat<f64>, path_y: &Mat<f64>) -> Result<f64, RoughError> {
        let n = path_x.nrows();
        let m = path_y.nrows();

        if n < 2 || m < 2 { return Ok(1.0); }

        // Compute increments (dx and dy)
        let dx = self.compute_increments(path_x);
        let dy = self.compute_increments(path_y);

        let mut prev_row = vec![1.0; m];
        let mut curr_row = vec![1.0; m];
        let sigma_sq = self.sigma * self.sigma;

        for i in 1..n {
            curr_row[0] = 1.0;
            
            // Get the current increment for path X
            // We use faer views to avoid copying
            let dxi = dx.as_ref().submatrix(i - 1, 0, 1, dx.ncols());
            
            // Pre-calculate dot products for this row: dxi ⋅ dy_all
            // dy * dxi^T
            let dots = &dy * dxi.transpose();

            for j in 1..m {
                let dot_prod = dots[(j - 1, 0)] * sigma_sq;
                
                let k_top = prev_row[j];
                let k_left = curr_row[j - 1];
                let k_diag = prev_row[j - 1];

                // Exponential Goursat update scheme
                // K_{i,j} = K_{i-1,j} + K_{i,j-1} + K_{i-1,j-1} * (exp(⟨dx, dy⟩) - 2)
                curr_row[j] = k_top + k_left + k_diag * (dot_prod.exp() - 2.0);
            }
            prev_row.copy_from_slice(&curr_row);
        }
        
        Ok(curr_row[m - 1])
    }

    pub fn compute_normalized(&self, path_x: &Mat<f64>, path_y: &Mat<f64>) -> Result<f64, RoughError> {
        let k_xx = self.compute(path_x, path_x)?;
        let k_yy = self.compute(path_y, path_y)?;
        let k_xy = self.compute(path_x, path_y)?;

        let den = (k_xx * k_yy).sqrt();
        if den < 1e-15 { return Ok(0.0); }
        
        let res = k_xy / den;
        Ok(res.clamp(-1.0, 1.0))
    }

    /// Computes the Gram Matrix for a collection of paths in parallel.
    pub fn gram_matrix(&self, paths: &[Mat<f64>]) -> Result<Mat<f64>, RoughError> {
        let n_paths = paths.len();
        let mut matrix = Mat::zeros(n_paths, n_paths);

        // We use a flat index approach to satisfy Rayon's slice requirements
        // Computing only the upper triangle due to symmetry
        let indices: Vec<(usize, usize)> = (0..n_paths)
            .flat_map(|i| (i..n_paths).map(move |j| (i, j)))
            .collect();

        let results: Vec<f64> = indices.par_iter().map(|&(i, j)| {
            self.compute_normalized(&paths[i], &paths[j]).unwrap_or(0.0)
        }).collect();

        for (idx, &(i, j)) in indices.iter().enumerate() {
            let val = results[idx];
            matrix[(i, j)] = val;
            matrix[(j, i)] = val;
        }

        Ok(matrix)
    }

    fn compute_increments(&self, path: &Mat<f64>) -> Mat<f64> {
        let n = path.nrows();
        let cols = path.ncols();
        let mut incs = Mat::zeros(n - 1, cols);
        
        for i in 0..n - 1 {
            for j in 0..cols {
                incs[(i, j)] = path[(i + 1, j)] - path[(i, j)];
            }
        }
        incs
    }
}
