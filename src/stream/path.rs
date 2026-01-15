use std::sync::Arc;
use ndarray::{Array1, Array2, Axis, s};
use crate::algebra::tensor::{Context, TruncatedTensor};
use crate::algebra::ops::SignatureOps;
use crate::algebra::errors::RoughError;

/// Core trait for all path types in the stream module.
pub trait LiePath {
    /// Returns the signature of the path over the interval [start, end].
    fn signature(&self, start: f64, end: f64) -> Result<TruncatedTensor<f64>, RoughError>;
    
    /// Returns the log-signature over [start, end].
    fn log_signature(&self, start: f64, end: f64) -> Result<TruncatedTensor<f64>, RoughError> {
        self.signature(start, end)?.log()
    }
}

// --- 1. Piecewise Linear Path ---

pub struct PiecewiseLinearPath {
    pub context: Arc<Context>,
    pub timestamps: Array1<f64>,
    pub values: Array2<f64>,
}

impl PiecewiseLinearPath {
    pub fn new(context: Arc<Context>, timestamps: Array1<f64>, values: Array2<f64>) -> Result<Self, RoughError> {
        if timestamps.len() != values.nrows() {
            return Err(RoughError::DimensionMismatch { expected: timestamps.len(), found: values.nrows() });
        }
        Ok(Self { context, timestamps, values })
    }

    fn interpolate(&self, t: f64) -> Array1<f64> {
        let n = self.timestamps.len();
        if t <= self.timestamps[0] { return self.values.row(0).to_owned(); }
        if t >= self.timestamps[n - 1] { return self.values.row(n - 1).to_owned(); }

        let idx = match self.timestamps.as_slice().unwrap().binary_search_by(|p| p.partial_cmp(&t).unwrap()) {
            Ok(i) => i,
            Err(i) => i - 1,
        };

        let t0 = self.timestamps[idx];
        let t1 = self.timestamps[idx + 1];
        let alpha = (t - t0) / (t1 - t0);
        let v0 = self.values.row(idx);
        let v1 = self.values.row(idx + 1);
        &v0.to_owned() + &((&v1.to_owned() - &v0.to_owned()) * alpha)
    }
}

impl LiePath for PiecewiseLinearPath {
    fn signature(&self, start: f64, end: f64) -> Result<TruncatedTensor<f64>, RoughError> {
        if start >= end { return Ok(TruncatedTensor::new_identity(self.context.clone())); }
        
        let start_val = self.interpolate(start);
        let end_val = self.interpolate(end);
        
        let mut points = Vec::new();
        points.push(start_val);
        for (i, &t) in self.timestamps.iter().enumerate() {
            if t > start && t < end { points.push(self.values.row(i).to_owned()); }
        }
        points.push(end_val);

        let mut result = TruncatedTensor::new_identity(self.context.clone());
        for window in points.windows(2) {
            let delta = &window[1] - &window[0];
            let mut inc_tensor = TruncatedTensor::new_zero(self.context.clone());
            let (off, _) = self.context.get_level_range(1)?;
            for i in 0..self.context.width { inc_tensor.data[off + i] = delta[i]; }
            result = result.try_multiply(&inc_tensor.exp()?)?;
        }
        Ok(result)
    }
}

// --- 2. Brownian Path (Rough Path via Wong-Zakai) ---



pub struct BrownianPath {
    pub context: Arc<Context>,
    pub sigma: f64,
    pub drift: Array1<f64>,
    pub resolution: usize, // Number of steps per unit time
}

impl BrownianPath {
    pub fn new(context: Arc<Context>, sigma: f64, drift: Array1<f64>, resolution: usize) -> Self {
        Self { context, sigma, drift, resolution }
    }
}

impl LiePath for BrownianPath {
    fn signature(&self, start: f64, end: f64) -> Result<TruncatedTensor<f64>, RoughError> {
        let duration = end - start;
        let num_steps = (duration * self.resolution as f64).ceil() as usize;
        let dt = duration / num_steps as f64;
        let sqrt_dt = dt.sqrt();
        
        let mut result = TruncatedTensor::new_identity(self.context.clone());
        let (off, _) = self.context.get_level_range(1)?;

        // Pseudo-random generation for increments
        // In full production, use rand_distr::Normal
        for _ in 0..num_steps {
            let mut inc_tensor = TruncatedTensor::new_zero(self.context.clone());
            for i in 0..self.context.width {
                // Simplified Normal(0, dt) for demonstration
                let dw = 0.05 * sqrt_dt; // Placeholder for actual RNG
                inc_tensor.data[off + i] = (dw * self.sigma) + (self.drift[i] * dt);
            }
            result = result.try_multiply(&inc_tensor.exp()?)?;
        }
        Ok(result)
    }
}

// --- 3. Lead-Lag Transformation Utility ---

pub struct LeadLagPath {
    pub inner: PiecewiseLinearPath,
}

impl LeadLagPath {
    /// Creates a Lead-Lag path from a d-dimensional time series.
    /// The resulting path has width 2d.
    pub fn from_data(context_2d: Arc<Context>, timestamps: Array1<f64>, values: Array2<f64>) -> Result<Self, RoughError> {
        let n = values.nrows();
        let d = values.ncols();
        
        // Lead-Lag expands points: for each segment [i, i+1], we create two steps.
        // This ensures the signature captures quadratic variation.
        let mut new_values = Array2::zeros((2 * n - 1, 2 * d));
        let mut new_ts = Array1::zeros(2 * n - 1);

        for i in 0..n {
            let row = values.row(i);
            // Time 2i: Both lead and lag are at values[i]
            new_ts[2 * i] = timestamps[i];
            for j in 0..d {
                new_values[[2 * i, j]] = row[j];     // Lead
                new_values[[2 * i, j + d]] = row[j]; // Lag
            }

            if i < n - 1 {
                // Time 2i+1: Lead moves to i+1, Lag stays at i
                new_ts[2 * i + 1] = (timestamps[i] + timestamps[i + 1]) / 2.0;
                let next_row = values.row(i + 1);
                for j in 0..d {
                    new_values[[2 * i + 1, j]] = next_row[j]; // Lead moved
                    new_values[[2 * i + 1, j + d]] = row[j];  // Lag stayed
                }
            }
        }

        let inner = PiecewiseLinearPath::new(context_2d, new_ts, new_values)?;
        Ok(Self { inner })
    }
}

impl LiePath for LeadLagPath {
    fn signature(&self, start: f64, end: f64) -> Result<TruncatedTensor<f64>, RoughError> {
        self.inner.signature(start, end)
    }
}
