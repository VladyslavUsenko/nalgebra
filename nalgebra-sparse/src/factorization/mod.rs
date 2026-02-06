//! Matrix factorization for sparse matrices.
//!
//! Currently, the only factorization provided here is the [`CscCholesky`] factorization.
mod cholesky;
pub mod ordering;
pub mod simplicial_cholesky;
pub mod solver;

pub use cholesky::*;
pub use simplicial_cholesky::{SimplicialLDLT, SimplicialLLT};
pub use ordering::{AmdOrdering, NaturalOrdering, SparseOrdering};
pub use solver::DirectSparseSolver;
