use ndarray::{Array1, Array2, s};
use crate::algebra::errors::RoughError;

pub struct SignatureKernel {
    pub sigma: f64,
}

impl SignatureKernel {
    pub fn new(sigma: f64) -> Self {
        Self { sigma }
    }

    /// Computes the raw Signature Kernel K(X, Y) using the exponential PDE update.
    pub fn compute(&self, path_x: &Array2<f64>, path_y: &Array2<f64>) -> Result<f64, RoughError> {
        let n = path_x.nrows();
        let m = path_y.nrows();

        if n < 2 || m < 2 { return Ok(1.0); }

        let dx = self.compute_increments(path_x);
        let dy = self.compute_increments(path_y);

        let mut prev_row = Array1::<f64>::ones(m);
        let mut curr_row = Array1::<f64>::ones(m);
        let sigma_sq = self.sigma * self.sigma;

        for i in 1..n {
            curr_row[0] = 1.0; 
            let dxi = dx.row(i - 1);
            let dots = dy.dot(&dxi) * sigma_sq;

            for j in 1..m {
                let dot_prod = dots[j - 1];
                let k_top = prev_row[j];
                let k_left = curr_row[j - 1];
                let k_diag = prev_row[j - 1];

                // Exponential Difference Scheme
                curr_row[j] = k_top + k_left + k_diag * (dot_prod.exp() - 2.0);
            }
            prev_row.assign(&curr_row);
        }
        Ok(curr_row[m - 1])
    }

    /// Computes the Normalized Signature Kernel: K(X, Y) / sqrt(K(X, X) * K(Y, Y))
    pub fn compute_normalized(&self, path_x: &Array2<f64>, path_y: &Array2<f64>) -> Result<f64, RoughError> {
        let k_xx = self.compute(path_x, path_x)?;
        let k_yy = self.compute(path_y, path_y)?;
        let k_xy = self.compute(path_x, path_y)?;

        let den = (k_xx * k_yy).sqrt();
        if den < 1e-15 { return Ok(0.0); }
        
        let mut res = k_xy / den;
        
        // Clamp to [-1, 1] for numerical stability
        if res > 1.0 { res = 1.0; }
        if res < -1.0 { res = -1.0; }
        
        Ok(res)
    }

    /// Computes the Gram Matrix for a collection of paths.
    /// Returns a square matrix where [i, j] is the kernel between path_i and path_j.
    pub fn gram_matrix(&self, paths: &[Array2<f64>]) -> Result<Array2<f64>, RoughError> {
        let n_paths = paths.len();
        let mut matrix = Array2::zeros((n_paths, n_paths));

        // Note: For production, consider using Rayon here for parallel execution:
        // matrix.axis_iter_mut(Axis(0)).into_par_iter()...
        for i in 0..n_paths {
            for j in i..n_paths {
                let val = self.compute_normalized(&paths[i], &paths[j])?;
                matrix[[i, j]] = val;
                matrix[[j, i]] = val; // Kernel is symmetric
            }
        }

        Ok(matrix)
    }

    fn compute_increments(&self, path: &Array2<f64>) -> Array2<f64> {
        let n = path.nrows();
        let p_next = path.slice(s![1.., ..]);
        let p_curr = path.slice(s![..n-1, ..]);
        &p_next - &p_curr
    }
}
