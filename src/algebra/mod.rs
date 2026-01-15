pub mod errors;
pub mod tensor;			// Truncated Tensor Algebra T^(N)(V)
pub mod lie;			// Free Lie Algebra L(V) & Hall Basis
pub mod ops;			// Algebraic ops: Shuffle, Adjoint, Antipode

pub use errors::RoughError;
pub use tensor::{Context, TruncatedTensor};
pub use ops::SignatureOps;
pub use lie::{LieElement, HallWord};
