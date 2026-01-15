#[derive(Debug, thiserror::Error)]
pub enum RoughError {
    #[error("Dimension mismatch: expected width {expected}, found {found}")]
    DimensionMismatch { expected: usize, found: usize },
    #[error("Tensor truncation depth overflow")]
    DepthOverflow,
    #[error("Memory allocation or indexing error")]
    InvalidIndex,
}
