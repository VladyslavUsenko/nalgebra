//! Direct sparse solver traits.

use nalgebra::{DMatrix, DMatrixView, DMatrixViewMut, DVector, DVectorView, DVectorViewMut, RealField};

/// Trait for direct sparse solvers.
pub trait DirectSparseSolver<T: RealField> {
    /// Solves the system `A x = b` where `x` and `b` are dense vectors.
    #[must_use]
    fn solve<'a>(&'a self, b: impl Into<DVectorView<'a, T>>) -> DVector<T> {
        let b = b.into();
        let mut output = b.clone_owned();
        self.solve_mut(&mut output);
        output
    }

    /// Solves the system `A x = b` where `x` and `b` are dense vectors.
    ///
    /// The result is stored in-place in `b`.
    fn solve_mut<'a>(&'a self, b: impl Into<DVectorViewMut<'a, T>>);

    /// Solves the system `A X = B` where `X` and `B` are dense matrices.
    #[must_use]
    fn solve_matrix<'a>(&'a self, b: impl Into<DMatrixView<'a, T>>) -> DMatrix<T> {
        let b = b.into();
        let mut output = b.clone_owned();
        self.solve_matrix_mut(&mut output);
        output
    }

    /// Solves the system `A X = B` where `X` and `B` are dense matrices.
    ///
    /// The result is stored in-place in `b`.
    fn solve_matrix_mut<'a>(&'a self, b: impl Into<DMatrixViewMut<'a, T>>);
}