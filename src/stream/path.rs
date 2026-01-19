use std::sync::Arc;
use faer::Mat;
use crate::algebra::tensor::{Context, TruncatedTensor};
use crate::algebra::ops::SignatureOps;
use crate::algebra::errors::RoughError;

pub trait LiePath {
    fn signature(&self, start: f64, end: f64) -> Result<TruncatedTensor<f64>, RoughError>;
    
    fn log_signature(&self, start: f64, end: f64) -> Result<TruncatedTensor<f64>, RoughError> {
        self.signature(start, end)?.log()
    }
}

// --- 1. Piecewise Linear Path ---

pub struct PiecewiseLinearPath {
    pub context: Arc<Context>,
    pub timestamps: Vec<f64>,
    pub values: Mat<f64>, // Each row is a time point, each column a dimension
}

impl PiecewiseLinearPath {
    pub fn new(context: Arc<Context>, timestamps: Vec<f64>, values: Mat<f64>) -> Result<Self, RoughError> {
        if timestamps.len() != values.nrows() {
            return Err(RoughError::DimensionMismatch { 
                expected: timestamps.len(), 
                found: values.nrows() 
            });
        }
        Ok(Self { context, timestamps, values })
    }

    /// Interpolates the path at time t using faer submatrices.
    fn interpolate(&self, t: f64) -> Mat<f64> {
        let n = self.timestamps.len();
        let width = self.values.ncols();
        
        if t <= self.timestamps[0] { 
            return self.values.as_ref().submatrix(0, 0, 1, width).to_owned(); 
        }
        if t >= self.timestamps[n - 1] { 
            return self.values.as_ref().submatrix(n - 1, 0, 1, width).to_owned(); 
        }

        let idx = match self.timestamps.binary_search_by(|p| p.partial_cmp(&t).unwrap()) {
            Ok(i) => i,
            Err(i) => i - 1,
        };

        let t0 = self.timestamps[idx];
        let t1 = self.timestamps[idx + 1];
        let alpha = (t - t0) / (t1 - t0);
        
        let v0 = self.values.as_ref().submatrix(idx, 0, 1, width);
        let v1 = self.values.as_ref().submatrix(idx + 1, 0, 1, width);
        
        // Linear interpolation: v0 + alpha * (v1 - v0)
        let mut result = Mat::new();
        result = v0.to_owned();
        for j in 0..width {
            result[(0, j)] += alpha * (v1[(0, j)] - v0[(0, j)]);
        }
        result
    }
}

impl PiecewiseLinearPath {
    fn get_interval_points(&self, start: f64, end: f64) -> Vec<Mat<f64>> {
        let width = self.values.ncols();
        let mut points = Vec::new();
        
        points.push(self.interpolate(start));
        
        for (i, &t) in self.timestamps.iter().enumerate() {
            if t > start && t < end {
                points.push(self.values.as_ref().submatrix(i, 0, 1, width).to_owned());
            }
        }
        
        points.push(self.interpolate(end));
        points
    }
}

impl LiePath for PiecewiseLinearPath {
    fn signature(&self, start: f64, end: f64) -> Result<TruncatedTensor<f64>, RoughError> {
        if start >= end { 
            return Ok(TruncatedTensor::new_identity(self.context.clone())); 
        }
        
        let width = self.context.width;
        let mut result = TruncatedTensor::new_identity(self.context.clone());
        let (off, _) = self.context.get_level_range(1)?;

        // 1. Get the starting point
        let mut prev_point = self.interpolate(start);

        // 2. Iterate through timestamps and process segments that fall within [start, end]
        for (i, &t) in self.timestamps.iter().enumerate() {
            if t > start && t < end {
                let current_point = self.values.as_ref().submatrix(i, 0, 1, width);
                
                // Process the increment
                self.apply_increment(&mut result, &prev_point.as_ref(), &current_point, off, width)?;
                
                // Update prev_point (avoiding reallocation where possible)
                prev_point.as_mut().copy_from(current_point);
            }
        }

        // 3. Close with the final interpolated end point
        let end_point = self.interpolate(end);
        self.apply_increment(&mut result, &prev_point.as_ref(), &end_point.as_ref(), off, width)?;

        Ok(result)
    }
}

impl PiecewiseLinearPath {
    /// Helper to perform the Chen's Identity multiplication for a single segment
    fn apply_increment(
        &self, 
        result: &mut TruncatedTensor<f64>, 
        v0: &faer::MatRef<f64>, 
        v1: &faer::MatRef<f64>,
        off: usize,
        width: usize
    ) -> Result<(), RoughError> {
        let mut inc_vec = TruncatedTensor::new_zero(self.context.clone());
        for j in 0..width {
            inc_vec.data[(off + j, 0)] = v1[(0, j)] - v0[(0, j)];
        }
        
        let exp_inc = inc_vec.exp_linear()?;
        *result = result.try_multiply(&exp_inc)?;
        Ok(())
    }
}

// --- 2. Lead-Lag Transformation ---

pub struct LeadLagPath {
    pub inner: PiecewiseLinearPath,
}

impl LeadLagPath {
    pub fn from_data(context_2d: Arc<Context>, timestamps: Vec<f64>, values: Mat<f64>) -> Result<Self, RoughError> {
        let n = values.nrows();
        let d = values.ncols();
        
        let mut new_values = Mat::zeros(2 * n - 1, 2 * d);
        let mut new_ts = Vec::with_capacity(2 * n - 1);

        for i in 0..n {
            new_ts.push(timestamps[i]);
            // Fill Lead/Lag at current timestamp
            for j in 0..d {
                new_values[(2 * i, j)] = values[(i, j)];     // Lead
                new_values[(2 * i, j + d)] = values[(i, j)]; // Lag
            }

            if i < n - 1 {
                // Interstitial point: Lead has moved, Lag stays behind
                new_ts.push((timestamps[i] + timestamps[i + 1]) / 2.0);
                for j in 0..d {
                    new_values[(2 * i + 1, j)] = values[(i + 1, j)]; // Lead moves to next
                    new_values[(2 * i + 1, j + d)] = values[(i, j)];  // Lag remains at current
                }
            }
        }

        let inner = PiecewiseLinearPath::new(context_2d, new_ts, new_values)?;
        Ok(Self { inner })
    }
}

impl LiePath for LeadLagPath {
    fn signature(&self, start: f64, end: f64) -> Result<TruncatedTensor<f64>, RoughError> {
        // We delegate the work to the inner PiecewiseLinearPath
        // which has been constructed with the lead-lag geometry.
        self.inner.signature(start, end)
    }
}
