use ndarray::{Array1, Array2, s};
use crate::algebra::errors::RoughError;

pub struct LogSignatureKernel {
    pub sigma: f64,
    pub degree: usize, 
}

impl LogSignatureKernel {
    pub fn new(sigma: f64, degree: usize) -> Self {
        Self { sigma, degree }
    }

    pub fn compute(&self, path_x: &Array2<f64>, path_y: &Array2<f64>) -> Result<f64, RoughError> {
        let n = path_x.nrows();
        let m = path_y.nrows();

        if n < 2 || m < 2 { return Ok(0.0); }

        let logs_x = self.compute_local_logs(path_x)?;
        let logs_y = self.compute_local_logs(path_y)?;

        let mut total_k = 0.0;
        for lx in &logs_x {
            for ly in &logs_y {
                total_k += self.base_kernel(lx, ly);
            }
        }

        // Averaging cross-similarities of path segments
        Ok(total_k / (logs_x.len() * logs_y.len()) as f64)
    }

    fn compute_local_logs(&self, path: &Array2<f64>) -> Result<Vec<Array1<f64>>, RoughError> {
        let n = path.nrows();
        let d = path.ncols();
        let mut logs = Vec::with_capacity(n - 1);

        for i in 0..n - 1 {
            let p1 = path.row(i);
            let p2 = path.row(i + 1);
            let delta = &p2 - &p1;

            if self.degree == 1 {
                logs.push(delta.to_owned());
            } else {
                // Degree 2: [Increments, Lévy Areas]
                let area_dim = (d * (d - 1)) / 2;
                let mut log_feat = Array1::<f64>::zeros(d + area_dim);
                
                // Copy increments (First order)
                log_feat.slice_mut(s![0..d]).assign(&delta);

                // Compute Lévy Area (Second order Lie Bracket)
                // Area_{jk} = 0.5 * integral(X_j dX_k - X_k dX_j)
                // For a linear segment, this is specifically useful when comparing 
                // different segments' orientations.
                let mut cursor = d;
                for j in 0..d {
                    for k in (j + 1)..d {
                        // For a straight segment, the internal area is 0,
                        // but we represent the component in the Lie Algebra.
                        log_feat[cursor] = 0.5 * (p1[j] * p2[k] - p1[k] * p2[j]);
                        cursor += 1;
                    }
                }
                logs.push(log_feat);
            }
        }
        Ok(logs)
    }

    fn base_kernel(&self, v1: &Array1<f64>, v2: &Array1<f64>) -> f64 {
        let diff = v1 - v2;
        let dist_sq = diff.dot(&diff);
        (-dist_sq / (2.0 * self.sigma * self.sigma)).exp()
    }

    pub fn compute_normalized(&self, path_x: &Array2<f64>, path_y: &Array2<f64>) -> Result<f64, RoughError> {
        let k_xx = self.compute(path_x, path_x)?;
        let k_yy = self.compute(path_y, path_y)?;
        let k_xy = self.compute(path_x, path_y)?;

        let den = (k_xx * k_yy).sqrt();
        if den < 1e-15 { return Ok(0.0); }
        let res = (k_xy / den).clamp(-1.0, 1.0);
        Ok(res)
    }
}
