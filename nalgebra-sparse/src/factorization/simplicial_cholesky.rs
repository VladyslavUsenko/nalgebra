//! Simplicial Cholesky factorization for sparse matrices.

use std::marker::PhantomData;

use nalgebra::{DMatrixViewMut, DVector, DVectorViewMut, RealField};
use crate::{ops::serial::spsolve_csc_lower_triangular, ops::Op, CscMatrix};
use crate::factorization::solver::DirectSparseSolver;

use super::ordering::{AmdOrdering, SparseOrdering};

/// Status of the most recent factorization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputationInfo {
    /// Factorization succeeded.
    Success,
    /// Factorization failed due to numerical issues.
    NumericalIssue,
    /// Factorization has not been initialized yet.
    NotInitialized,
}

/// Trait for specializing numerical factorization (LLT vs LDLT).
pub trait FactorizationTrait<T: RealField + Copy> {
    /// Compute (l_ki, update_factor, diag_update).
    fn compute_factors(yi: T, diag_i: T, l_ii: T) -> (T, T, T);
    /// Whether to skip the diagonal element of L in the update loop.
    fn skip_diag_in_update() -> bool;
    /// Compute the final diagonal entry for column k.
    fn finalize_diag(d: T) -> T;
    /// Whether this is an LDLT factorization.
    fn is_ldlt() -> bool;
}

/// LLT factorization kernel.
#[derive(Debug, Clone, Copy)]
pub struct LltKernel;
impl<T: RealField + Copy> FactorizationTrait<T> for LltKernel {
    #[inline(always)]
    fn compute_factors(yi: T, _diag_i: T, l_ii: T) -> (T, T, T) {
        let l_ki = yi / l_ii;
        (l_ki, l_ki, l_ki * l_ki)
    }
    #[inline(always)]
    fn skip_diag_in_update() -> bool {
        true
    }
    #[inline(always)]
    fn finalize_diag(d: T) -> T {
        d.sqrt()
    }
    #[inline(always)]
    fn is_ldlt() -> bool {
        false
    }
}

/// LDLT factorization kernel.
#[derive(Debug, Clone, Copy)]
pub struct LdltKernel;
impl<T: RealField + Copy> FactorizationTrait<T> for LdltKernel {
    #[inline(always)]
    fn compute_factors(yi: T, diag_i: T, _l_ii: T) -> (T, T, T) {
        let l_ki = yi / diag_i;
        (l_ki, yi, l_ki * yi)
    }
    #[inline(always)]
    fn skip_diag_in_update() -> bool {
        false
    }
    #[inline(always)]
    fn finalize_diag(d: T) -> T {
        d
    }
    #[inline(always)]
    fn is_ldlt() -> bool {
        true
    }
}

/// Unified numerical factorization kernel.
/// Ported from Eigen's SimplicialCholesky_impl.h with Rust optimizations.
pub fn factorize_numerical<T: RealField + Copy, K: FactorizationTrait<T>>(
    n: usize,
    ap_upper: &CscMatrix<T>,
    parent: &[usize],
    l_col_offsets: &[usize],
    l_row_indices: &mut [usize],
    l_values: &mut [T],
    d_diag: &mut [T],
    y: &mut [T],
    pattern: &mut [u32],
    tags: &mut [u32],
    non_zeros_per_col: &mut [u32],
    tag_token: &mut u32,
) -> bool {
    non_zeros_per_col.fill(0);

    let mut ok = true;

    for k in 0..n {
        let top = scatter_ap_column(k, ap_upper, parent, y, pattern, tags, tag_token);

        // Compute numerical values
        let mut d = y[k];
        y[k] = T::zero();

        for &i_u32 in pattern.iter().take(n).skip(top) {
            let i = i_u32 as usize;
            let yi = y[i];
            y[i] = T::zero();

            let p_diag = l_col_offsets[i];

            // For LDLT, l_ii is not used. For LLT, diag_i is not used.
            // The compiler should optimize these out based on K.
            let l_ii = if !K::is_ldlt() { l_values[p_diag] } else { T::zero() };
            let diag_i = if K::is_ldlt() { d_diag[i] } else { T::zero() };

            let (l_ki, factor, diag_update) = K::compute_factors(yi, diag_i, l_ii);

            // Update Y using column i
            let start_col_i = if K::skip_diag_in_update() { p_diag + 1 } else { p_diag };
            let nnz_i = non_zeros_per_col[i] as usize;
            let count = if K::skip_diag_in_update() { nnz_i.saturating_sub(1) } else { nnz_i };

            let col_rows = &l_row_indices[start_col_i..start_col_i + count];
            let col_vals = &l_values[start_col_i..start_col_i + count];

            for (&row_idx, &val) in col_rows.iter().zip(col_vals.iter()) {
                y[row_idx] -= val * factor;
            }

            d -= diag_update;

            // Store L(k, i)
            let p_new = l_col_offsets[i] + non_zeros_per_col[i] as usize;
            l_row_indices[p_new] = k;
            l_values[p_new] = l_ki;
            non_zeros_per_col[i] += 1;
        }

        if K::is_ldlt() {
            d_diag[k] = d;
            if d == T::zero() { ok = false; }
        } else {
            if d <= T::zero() {
                ok = false;
                d = T::from_f64(1e-10).unwrap();
            }
            let l_kk = K::finalize_diag(d);
            let p_diag_k = l_col_offsets[k];
            l_row_indices[p_diag_k] = k;
            l_values[p_diag_k] = l_kk;
            non_zeros_per_col[k] += 1;
        }
    }
    ok
}

/// Workspace for the numerical factorization phase.
pub struct FactorizationWorkspace<T: RealField + Copy> {
    /// Dense storage for the current column being processed.
    pub y: Vec<T>,
    /// Sparsity pattern of the current column.
    pub pattern: Vec<u32>,
    /// Tags for the elimination tree path discovery.
    pub tags: Vec<u32>,
    /// Number of non-zeros per column in the factors.
    pub non_zeros_per_col: Vec<u32>,
    /// Current tag token for workspace management.
    pub tag_token: u32,
    /// Dummy diagonal for LLT kernel compatibility.
    pub dummy_diag: Vec<T>,
}

impl<T: RealField + Copy> FactorizationWorkspace<T> {
    /// Create a new workspace for a matrix of size `n`.
    pub fn new(n: usize) -> Self {
        Self {
            y: vec![T::zero(); n],
            pattern: vec![0; n],
            tags: vec![u32::MAX; n],
            non_zeros_per_col: vec![0; n],
            tag_token: 0,
            dummy_diag: vec![T::zero(); n],
        }
    }

    /// Resize the workspace for a new matrix size.
    pub fn resize(&mut self, n: usize) {
        self.y.resize(n, T::zero());
        self.pattern.resize(n, 0);
        self.tags.resize(n, u32::MAX);
        self.non_zeros_per_col.resize(n, 0);
        self.dummy_diag.resize(n, T::zero());
    }
}

/// Scatter a column of the permuted matrix into the dense workspace and find the elimination tree path.
#[inline(always)]
pub fn scatter_ap_column<T: RealField + Copy>(
    k: usize,
    ap_upper: &CscMatrix<T>,
    parent: &[usize],
    y: &mut [T],
    pattern: &mut [u32],
    tags: &mut [u32],
    tag_token: &mut u32,
) -> usize {
    let n = ap_upper.nrows();
    *tag_token = tag_token.wrapping_add(1);
    if *tag_token == 0 {
        tags.fill(u32::MAX);
        *tag_token = 1;
    }
    let mark = *tag_token;
    tags[k] = mark;

    let mut top = n;

    let start_ap = ap_upper.col_offsets()[k];
    let end_ap = ap_upper.col_offsets()[k + 1];
    let ap_row_indices = ap_upper.row_indices();
    let ap_vals = ap_upper.values();

    for idx in start_ap..end_ap {
        let i = ap_row_indices[idx];
        let val = ap_vals[idx];
        y[i] = val;

        if i == k {
            continue;
        }

        let mut curr = i;
        let mut len = 0;
        while tags[curr] != mark {
            pattern[len] = curr as u32;
            len += 1;
            tags[curr] = mark;
            curr = parent[curr];
        }
        while len > 0 {
            len -= 1;
            top -= 1;
            pattern[top] = pattern[len];
        }
    }
    top
}

/// Results of the symbolic analysis phase.
pub struct SymbolicFactorization<T: RealField + Copy> {
    /// Permuted upper triangular part of the matrix.
    pub ap_upper: CscMatrix<T>,
    /// Mapping from the input matrix values to `ap_upper` values.
    pub value_map: Vec<usize>,
    /// Permutation vector.
    pub perm: Vec<usize>,
    /// Parent pointers in the elimination tree.
    pub parent: Vec<usize>,
    /// Column counts in the factors.
    pub col_counts: Vec<usize>,
}

#[derive(Debug, Clone)]
struct DisjointSet {
    parent: Vec<usize>,
}

impl DisjointSet {
    #[inline]
    fn new(size: usize) -> Self {
        Self {
            parent: (0..size).collect(),
        }
    }

    #[inline]
    fn find(&mut self, mut i: usize) -> usize {
        let mut root = i;
        while self.parent[root] != root {
            root = self.parent[root];
        }
        while self.parent[i] != root {
            let next = self.parent[i];
            self.parent[i] = root;
            i = next;
        }
        root
    }

    #[inline]
    fn set_parent(&mut self, i: usize, p: usize) {
        self.parent[i] = p;
    }
}

/// Compute the elimination tree and a postorder traversal from the higher adjacency.
pub fn compute_etree(
    n: usize,
    hadj_offsets: &[usize],
    hadj_indices: &[usize],
) -> (Vec<usize>, Vec<usize>) {
    let mut parent = vec![usize::MAX; n];
    let mut ancestor = DisjointSet::new(n);

    for j in 0..n {
        let start = hadj_offsets[j];
        let end = hadj_offsets[j + 1];

        for &i in &hadj_indices[start..end] {
            let r = ancestor.find(i);
            if r != j {
                parent[r] = j;
                ancestor.set_parent(r, j);
            }
        }
    }

    let mut first_child = vec![usize::MAX; n];
    let mut next_sibling = vec![usize::MAX; n];
    for (i, &p) in parent.iter().enumerate().take(n) {
        if p != usize::MAX {
            next_sibling[i] = first_child[p];
            first_child[p] = i;
        }
    }

    let mut post = Vec::with_capacity(n);
    let mut stack = Vec::with_capacity(n);
    for i in 0..n {
        if parent[i] == usize::MAX {
            stack.push(i);
            while let Some(&u) = stack.last() {
                if first_child[u] != usize::MAX {
                    let v = first_child[u];
                    stack.push(v);
                    first_child[u] = next_sibling[v];
                } else {
                    post.push(u);
                    stack.pop();
                }
            }
        }
    }

    (parent, post)
}

/// Compute column counts for the symbolic factorization.
pub fn compute_col_counts(
    n: usize,
    col_offsets: &[usize],
    row_indices: &[usize],
    parent: &[usize],
    post: &[usize],
) -> Vec<usize> {
    let mut col_counts = vec![0isize; n];
    let mut is_leaf = vec![true; n];

    for &p in parent {
        if p != usize::MAX {
            is_leaf[p] = false;
        }
    }
    for (j, &leaf) in is_leaf.iter().enumerate() {
        if leaf {
            col_counts[j] = 1;
        }
    }

    let mut ancestor = DisjointSet::new(n);
    let mut prev_leaf = vec![usize::MAX; n];

    for &j in post {
        let start = col_offsets[j];
        let end = col_offsets[j + 1];

        for &i in &row_indices[start..end] {
            if i <= j {
                continue;
            }

            col_counts[j] += 1;

            let r = prev_leaf[i];
            if r != usize::MAX {
                let q = ancestor.find(r);
                col_counts[q] -= 1;
            }
            prev_leaf[i] = j;
        }

        if parent[j] != usize::MAX {
            ancestor.set_parent(j, parent[j]);
        }
    }

    for j in 0..n {
        let p = parent[j];
        if p != usize::MAX {
            col_counts[p] += col_counts[j] - 1;
        }
    }

    col_counts.into_iter().map(|c| c as usize).collect()
}

/// Allocate a CSC matrix with dummy row indices.
pub fn init_csc_structure<T: RealField + Copy>(
    n: usize,
    col_counts: &[usize],
    strict_lower: bool,
) -> CscMatrix<T> {
    let mut col_offsets = Vec::with_capacity(n + 1);
    col_offsets.push(0);
    let mut nnz = 0;
    for &count in col_counts {
        nnz += count;
        col_offsets.push(nnz);
    }
    let mut row_indices = vec![0; nnz];
    let values = vec![T::zero(); nnz];

    for j in 0..n {
        let start = col_offsets[j];
        let end = col_offsets[j + 1];
        let base_row = if strict_lower { j + 1 } else { j };
        for (k, idx) in (start..end).enumerate() {
            row_indices[idx] = base_row + k;
        }
    }

    CscMatrix::try_from_csc_data(n, n, col_offsets, row_indices, values).unwrap()
}

/// Compute the inverse permutation.
pub fn invert_permutation(perm: &[usize]) -> Vec<usize> {
    let mut pinv = vec![0; perm.len()];
    for (new_idx, &old_idx) in perm.iter().enumerate() {
        pinv[old_idx] = new_idx;
    }
    pinv
}

/// Transpose CSC while maintaining sorted row indices.
pub fn transpose_csc_with_mapping<T: RealField + Copy>(
    matrix: &CscMatrix<T>,
    lower_to_upper_only: bool,
) -> (CscMatrix<T>, Vec<usize>) {
    let n = matrix.nrows();
    let m = matrix.ncols();
    let nnz_in = matrix.nnz();
    let mut row_counts = vec![0usize; n];

    let col_offsets_in = matrix.col_offsets();
    let row_indices_in = matrix.row_indices();

    for col in 0..m {
        let start = col_offsets_in[col];
        let end = col_offsets_in[col + 1];
        for &row in &row_indices_in[start..end] {
            if !lower_to_upper_only || row >= col {
                row_counts[row] += 1;
            }
        }
    }

    let mut new_col_offsets = Vec::with_capacity(n + 1);
    new_col_offsets.push(0);
    let mut curr_offset = 0;
    for &count in &row_counts {
        curr_offset += count;
        new_col_offsets.push(curr_offset);
    }

    let nnz_out = curr_offset;
    let mut new_row_indices = vec![0usize; nnz_out];
    let mut new_values = vec![T::zero(); nnz_out];
    let mut value_map = vec![usize::MAX; nnz_in];
    let mut write_ptr = new_col_offsets.clone();

    let matrix_values = matrix.values();

    for col in 0..m {
        let start = col_offsets_in[col];
        let end = col_offsets_in[col + 1];
        for idx in start..end {
            let row = row_indices_in[idx];
            if !lower_to_upper_only || row >= col {
                let pos = write_ptr[row];
                new_row_indices[pos] = col;
                new_values[pos] = matrix_values[idx];
                value_map[idx] = pos;
                write_ptr[row] += 1;
            }
        }
    }

    (
        CscMatrix::try_from_csc_data(n, m, new_col_offsets, new_row_indices, new_values).unwrap(),
        value_map,
    )
}

/// Permute symmetric matrix. Uses sorting-free O(NNZ) algorithm.
pub fn permute_symmetric_with_pinv_mapping<T: RealField + Copy>(
    matrix: &CscMatrix<T>,
    pinv: &[usize],
    to_lower: bool,
) -> (CscMatrix<T>, Vec<usize>) {
    let n = matrix.nrows();
    let nnz_in = matrix.nnz();

    let matrix_col_offsets = matrix.col_offsets();
    let matrix_row_indices = matrix.row_indices();
    let matrix_values = matrix.values();

    let mut col_counts = vec![0usize; n];
    for col in 0..n {
        let start = matrix_col_offsets[col];
        let end = matrix_col_offsets[col + 1];
        for &row in &matrix_row_indices[start..end] {
            if row < col {
                continue;
            }
            let new_row = pinv[row];
            let new_col = pinv[col];
            let target_col = if new_row >= new_col { new_col } else { new_row };
            col_counts[target_col] += 1;
        }
    }

    let mut col_offsets = Vec::with_capacity(n + 1);
    col_offsets.push(0);
    let mut curr_offset = 0;
    for &count in &col_counts {
        curr_offset += count;
        col_offsets.push(curr_offset);
    }

    let mut row_indices = vec![0usize; curr_offset];
    let mut values = vec![T::zero(); curr_offset];
    let mut value_map_unsorted = vec![usize::MAX; nnz_in];
    let mut write_ptr = col_offsets.clone();

    for col in 0..n {
        let start = matrix_col_offsets[col];
        let end = matrix_col_offsets[col + 1];
        for idx in start..end {
            let row = matrix_row_indices[idx];
            if row < col {
                continue;
            }
            let val = matrix_values[idx];
            let new_row = pinv[row];
            let new_col = pinv[col];
            let (target_row, target_col) = if new_row >= new_col {
                (new_row, new_col)
            } else {
                (new_col, new_row)
            };
            let pos = write_ptr[target_col];
            row_indices[pos] = target_row;
            values[pos] = val;
            value_map_unsorted[idx] = pos;
            write_ptr[target_col] += 1;
        }
    }

    let nnz_out = curr_offset;
    let mut row_counts_2 = vec![0usize; n];
    for &r in &row_indices {
        row_counts_2[r] += 1;
    }
    let mut col_offsets_2 = Vec::with_capacity(n + 1);
    col_offsets_2.push(0);
    let mut curr_offset_2 = 0;
    for &count in &row_counts_2 {
        curr_offset_2 += count;
        col_offsets_2.push(curr_offset_2);
    }

    let mut row_indices_2 = vec![0usize; nnz_out];
    let mut values_2 = vec![T::zero(); nnz_out];
    let mut map_to_sorted = vec![0usize; nnz_out];
    let mut write_ptr_2 = col_offsets_2.clone();

    for c in 0..n {
        let start = col_offsets[c];
        let end = col_offsets[c + 1];
        for pos in start..end {
            let r = row_indices[pos];
            let val = values[pos];
            let out_pos = write_ptr_2[r];
            row_indices_2[out_pos] = c;
            values_2[out_pos] = val;
            map_to_sorted[pos] = out_pos;
            write_ptr_2[r] += 1;
        }
    }

    let ap_upper_sorted =
        CscMatrix::try_from_csc_data(n, n, col_offsets_2, row_indices_2, values_2).unwrap();

    if to_lower {
        let (ap_lower, map_to_lower) = transpose_csc_with_mapping(&ap_upper_sorted, false);
        for p1 in value_map_unsorted.iter_mut() {
            if *p1 != usize::MAX {
                *p1 = map_to_lower[map_to_sorted[*p1]];
            }
        }
        (ap_lower, value_map_unsorted)
    } else {
        for p1 in value_map_unsorted.iter_mut() {
            if *p1 != usize::MAX {
                *p1 = map_to_sorted[*p1];
            }
        }
        (ap_upper_sorted, value_map_unsorted)
    }
}

/// Analyze the sparsity pattern of a matrix and prepare for factorization.
pub fn analyze_pattern_common<T: RealField + Copy, O: SparseOrdering>(
    matrix: &CscMatrix<T>,
    assume_symmetric: bool,
    self_adjoint_view: bool,
) -> SymbolicFactorization<T> {
    let n = matrix.nrows();
    assert_eq!(n, matrix.ncols(), "Matrix must be square");

    let mut _ap_lower_tmp = None;

    let (ap_upper, value_map, perm, ap_lower_ref) = if O::is_natural() {
        let (ap_upper, value_map) = transpose_csc_with_mapping(matrix, true);
        (ap_upper, value_map, Vec::new(), matrix)
    } else {
        let perm = O::compute_permutation(matrix, assume_symmetric, self_adjoint_view);
        let pinv = invert_permutation(&perm);

        let (ap_lower, value_map_lower) = permute_symmetric_with_pinv_mapping(matrix, &pinv, true);
        let (ap_upper, map_to_upper) = transpose_csc_with_mapping(&ap_lower, false);

        let mut final_value_map = value_map_lower;
        for p_lower in final_value_map.iter_mut() {
            if *p_lower != usize::MAX {
                *p_lower = map_to_upper[*p_lower];
            }
        }
        _ap_lower_tmp = Some(ap_lower);
        (ap_upper, final_value_map, perm, _ap_lower_tmp.as_ref().unwrap())
    };

    let (parent, post) = compute_etree(n, ap_upper.col_offsets(), ap_upper.row_indices());
    let col_counts = compute_col_counts(
        n,
        ap_lower_ref.col_offsets(),
        ap_lower_ref.row_indices(),
        &parent,
        &post,
    );

    SymbolicFactorization {
        ap_upper,
        value_map,
        perm,
        parent,
        col_counts,
    }
}

/// Base struct for Simplicial Cholesky factorizations.
pub struct SimplicialCholeskyBase<T: RealField + Copy, O: SparseOrdering> {
    l_matrix: Option<CscMatrix<T>>,
    symbolic: Option<SymbolicFactorization<T>>,
    workspace: FactorizationWorkspace<T>,

    /// Status of the most recent computation.
    pub info: ComputationInfo,
    assume_symmetric: bool,
    self_adjoint_view: bool,
    _ordering: PhantomData<O>,
}

impl<T: RealField + Copy, O: SparseOrdering> SimplicialCholeskyBase<T, O> {
    /// Create a new, uninitialized base.
    pub fn new() -> Self {
        Self {
            l_matrix: None,
            symbolic: None,
            workspace: FactorizationWorkspace::new(0),
            info: ComputationInfo::NotInitialized,
            assume_symmetric: false,
            self_adjoint_view: false,
            _ordering: PhantomData,
        }
    }

    /// Indicate whether the input stores the full symmetric pattern.
    pub fn set_assume_symmetric(&mut self, assume_symmetric: bool) {
        self.assume_symmetric = assume_symmetric;
    }

    /// Indicate whether the input stores the lower triangle of a self-adjoint matrix.
    pub fn set_self_adjoint_view(&mut self, self_adjoint_view: bool) {
        self.self_adjoint_view = self_adjoint_view;
    }

    /// Analyze the sparsity pattern for later factorization.
    pub fn analyze_pattern(&mut self, matrix: &CscMatrix<T>, strict_lower: bool) {
        let n = matrix.nrows();
        let symbolic = analyze_pattern_common::<T, O>(
            matrix,
            self.assume_symmetric,
            self.self_adjoint_view,
        );

        let mut col_counts = symbolic.col_counts.clone();
        if strict_lower {
            for count in &mut col_counts {
                if *count > 0 {
                    *count -= 1;
                }
            }
        }

        self.l_matrix = Some(init_csc_structure(n, &col_counts, strict_lower));
        self.workspace.resize(n);
        self.symbolic = Some(symbolic);
        self.info = ComputationInfo::Success;
    }

    /// Factorize a matrix with a previously analyzed pattern.
    pub fn factorize<K: FactorizationTrait<T>>(
        &mut self,
        matrix: &CscMatrix<T>,
        d_diag: &mut [T],
    ) {
        if let ComputationInfo::NotInitialized = self.info {
            return;
        }

        let n = matrix.nrows();
        let mut symbolic = self.symbolic.take().unwrap();

        let ap_values = symbolic.ap_upper.values_mut();
        let matrix_values = matrix.values();
        for (idx, &target_pos) in symbolic.value_map.iter().enumerate() {
            if target_pos != usize::MAX {
                ap_values[target_pos] = matrix_values[idx];
            }
        }

        let l_matrix = self.l_matrix.take().unwrap();
        let (l_col_offsets, mut l_row_indices, mut l_values) = l_matrix.disassemble();

        let ok = factorize_numerical::<T, K>(
            n,
            &symbolic.ap_upper,
            &symbolic.parent,
            &l_col_offsets,
            &mut l_row_indices,
            &mut l_values,
            d_diag,
            &mut self.workspace.y,
            &mut self.workspace.pattern,
            &mut self.workspace.tags,
            &mut self.workspace.non_zeros_per_col,
            &mut self.workspace.tag_token,
        );

        self.l_matrix = Some(
            CscMatrix::try_from_csc_data(n, n, l_col_offsets, l_row_indices, l_values).unwrap(),
        );
        self.symbolic = Some(symbolic);
        self.info = if ok {
            ComputationInfo::Success
        } else {
            ComputationInfo::NumericalIssue
        };
    }
}

/// Simplicial LL^T Cholesky factorization for sparse matrices.
pub struct SimplicialLLT<T: RealField + Copy, O: SparseOrdering = AmdOrdering> {
    base: SimplicialCholeskyBase<T, O>,
}

impl<T: RealField + Copy, O: SparseOrdering> DirectSparseSolver<T> for SimplicialLLT<T, O> {
    fn solve_mut<'a>(&'a self, b: impl Into<DVectorViewMut<'a, T>>) {
        let mut b = b.into();
        if let (Some(l), Some(sym)) = (&self.base.l_matrix, &self.base.symbolic) {
            let mut x = if !O::is_natural() {
                let mut pb = DVector::zeros(b.len());
                for (new_idx, &old_idx) in sym.perm.iter().enumerate() {
                    pb[new_idx] = b[old_idx];
                }
                pb
            } else {
                b.clone_owned()
            };

            spsolve_csc_lower_triangular(Op::NoOp(l), &mut x).unwrap();

            let n = x.len();
            let l_col_offsets = l.col_offsets();
            let l_row_indices = l.row_indices();
            let l_values = l.values();

            for i in (0..n).rev() {
                let col_start = l_col_offsets[i];
                let col_end = l_col_offsets[i + 1];
                let l_ii = l_values[col_start];

                let mut dot = T::zero();
                for idx in (col_start + 1)..col_end {
                    let j = l_row_indices[idx];
                    let val = l_values[idx];
                    dot += val * x[j];
                }

                x[i] = (x[i] - dot) / l_ii;
            }

            if !O::is_natural() {
                for (new_idx, &old_idx) in sym.perm.iter().enumerate() {
                    b[old_idx] = x[new_idx];
                }
            } else {
                b.copy_from(&x);
            }
        }
    }

    fn solve_matrix_mut<'a>(&'a self, b: impl Into<DMatrixViewMut<'a, T>>) {
        let mut b = b.into();
        for mut col in b.column_iter_mut() {
            let mut col_vec = col.clone_owned();
            self.solve_mut(&mut col_vec);
            col.copy_from(&col_vec);
        }
    }
}

impl<T: RealField + Copy, O: SparseOrdering> SimplicialLLT<T, O> {
    /// Create a new, uninitialized factorization.
    pub fn new() -> Self {
        Self {
            base: SimplicialCholeskyBase::new(),
        }
    }

    /// Indicate whether the input stores the full symmetric pattern.
    pub fn set_assume_symmetric(&mut self, assume_symmetric: bool) {
        self.base.set_assume_symmetric(assume_symmetric);
    }

    /// Indicate whether the input stores the lower triangle of a self-adjoint matrix.
    pub fn set_self_adjoint_view(&mut self, self_adjoint_view: bool) {
        self.base.set_self_adjoint_view(self_adjoint_view);
    }

    /// Analyze the pattern and factorize the matrix.
    pub fn compute(&mut self, matrix: &CscMatrix<T>) {
        self.analyze_pattern(matrix);
        self.factorize(matrix);
    }

    /// Analyze the sparsity pattern for later factorization.
    pub fn analyze_pattern(&mut self, matrix: &CscMatrix<T>) {
        self.base.analyze_pattern(matrix, false);
    }

    /// Factorize a matrix with a previously analyzed pattern.
    pub fn factorize(&mut self, matrix: &CscMatrix<T>) {
        let mut dummy_diag = std::mem::take(&mut self.base.workspace.dummy_diag);
        self.base.factorize::<LltKernel>(matrix, &mut dummy_diag);
        self.base.workspace.dummy_diag = dummy_diag;
    }

    /// Compute the determinant from the current factorization.
    pub fn determinant(&self) -> Option<T> {
        self.base.l_matrix.as_ref().map(|l| {
            let n = l.ncols();
            let mut det_l = T::one();
            for i in 0..n {
                let diag_index = l.col_offsets()[i];
                det_l *= l.values()[diag_index];
            }
            det_l * det_l
        })
    }

    /// Access the computed L factor.
    pub fn l_matrix(&self) -> Option<&CscMatrix<T>> {
        self.base.l_matrix.as_ref()
    }

    /// Status of the most recent computation.
    pub fn info(&self) -> ComputationInfo {
        self.base.info
    }
}

impl<T: RealField + Copy, O: SparseOrdering> Default for SimplicialLLT<T, O> {
    fn default() -> Self {
        Self::new()
    }
}

/// Simplicial LDL^T Cholesky factorization for sparse matrices.
pub struct SimplicialLDLT<T: RealField + Copy, O: SparseOrdering = AmdOrdering> {
    base: SimplicialCholeskyBase<T, O>,
    d_diag: Option<DVector<T>>, // Diagonal D
}

impl<T: RealField + Copy, O: SparseOrdering> DirectSparseSolver<T> for SimplicialLDLT<T, O> {
    fn solve_mut<'a>(&'a self, b: impl Into<DVectorViewMut<'a, T>>) {
        let mut b = b.into();
        if let (Some(l), Some(d), Some(sym)) = (&self.base.l_matrix, &self.d_diag, &self.base.symbolic) {
            let mut x = if !O::is_natural() {
                let mut pb = DVector::zeros(b.len());
                for (new_idx, &old_idx) in sym.perm.iter().enumerate() {
                    pb[new_idx] = b[old_idx];
                }
                pb
            } else {
                b.clone_owned()
            };

            let n = x.len();
            let l_col_offsets = l.col_offsets();
            let l_row_indices = l.row_indices();
            let l_values = l.values();

            for j in 0..n {
                let col_start = l_col_offsets[j];
                let col_end = l_col_offsets[j + 1];
                let xj = x[j];

                for idx in col_start..col_end {
                    let i = l_row_indices[idx];
                    let val = l_values[idx];
                    x[i] -= val * xj;
                }
            }

            for i in 0..n {
                x[i] /= d[i];
            }

            for i in (0..n).rev() {
                let col_start = l_col_offsets[i];
                let col_end = l_col_offsets[i + 1];

                let mut dot = T::zero();
                for idx in col_start..col_end {
                    let j = l_row_indices[idx];
                    let val = l_values[idx];
                    dot += val * x[j];
                }
                x[i] -= dot;
            }

            if !O::is_natural() {
                for (new_idx, &old_idx) in sym.perm.iter().enumerate() {
                    b[old_idx] = x[new_idx];
                }
            } else {
                b.copy_from(&x);
            }
        }
    }

    fn solve_matrix_mut<'a>(&'a self, b: impl Into<DMatrixViewMut<'a, T>>) {
        let mut b = b.into();
        for mut col in b.column_iter_mut() {
            let mut col_vec = col.clone_owned();
            self.solve_mut(&mut col_vec);
            col.copy_from(&col_vec);
        }
    }
}

impl<T: RealField + Copy, O: SparseOrdering> SimplicialLDLT<T, O> {
    /// Create a new, uninitialized factorization.
    pub fn new() -> Self {
        Self {
            base: SimplicialCholeskyBase::new(),
            d_diag: None,
        }
    }

    /// Indicate whether the input stores the full symmetric pattern.
    pub fn set_assume_symmetric(&mut self, assume_symmetric: bool) {
        self.base.set_assume_symmetric(assume_symmetric);
    }

    /// Indicate whether the input stores the lower triangle of a self-adjoint matrix.
    pub fn set_self_adjoint_view(&mut self, self_adjoint_view: bool) {
        self.base.set_self_adjoint_view(self_adjoint_view);
    }

    /// Analyze the pattern and factorize the matrix.
    pub fn compute(&mut self, matrix: &CscMatrix<T>) {
        self.analyze_pattern(matrix);
        self.factorize(matrix);
    }

    /// Analyze the sparsity pattern for later factorization.
    pub fn analyze_pattern(&mut self, matrix: &CscMatrix<T>) {
        self.base.analyze_pattern(matrix, true);
    }

    /// Factorize a matrix with a previously analyzed pattern.
    pub fn factorize(&mut self, matrix: &CscMatrix<T>) {
        let n = matrix.nrows();
        let mut d_diag = DVector::zeros(n);
        self.base.factorize::<LdltKernel>(matrix, d_diag.as_mut_slice());
        self.d_diag = Some(d_diag);
    }

    /// Compute the determinant from the current factorization.
    pub fn determinant(&self) -> Option<T> {
        self.d_diag
            .as_ref()
            .map(|d| d.iter().fold(T::one(), |acc, val| acc * *val))
    }

    /// Access the computed strictly lower L factor.
    pub fn l_matrix(&self) -> Option<&CscMatrix<T>> {
        self.base.l_matrix.as_ref()
    }

    /// Status of the most recent computation.
    pub fn info(&self) -> ComputationInfo {
        self.base.info
    }
}

impl<T: RealField + Copy, O: SparseOrdering> Default for SimplicialLDLT<T, O> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{DMatrix, DVector};
    use crate::{CooMatrix, CscMatrix};

    #[test]
    fn test_simple_cholesky_llt() {
        let mut coo = CooMatrix::new(3, 3);
        coo.push(0, 0, 4.0);
        coo.push(0, 1, 1.0);
        coo.push(1, 0, 1.0);
        coo.push(1, 1, 4.0);
        coo.push(1, 2, 1.0);
        coo.push(2, 1, 1.0);
        coo.push(2, 2, 4.0);

        let h = CscMatrix::from(&coo);

        let mut llt = SimplicialLLT::<f64>::new();
        llt.compute(&h);

        assert_eq!(llt.info(), ComputationInfo::Success);

        let b = DVector::from_vec(vec![1.0, 2.0, 3.0]);
        let x = llt.solve(&b);

        let h_dense = DMatrix::from_vec(3, 3, vec![4.0, 1.0, 0.0, 1.0, 4.0, 1.0, 0.0, 1.0, 4.0]).transpose();
        let b_computed = &h_dense * &x;

        assert!((b_computed - b).norm() < 1e-10);
    }

    #[test]
    fn test_simple_cholesky_ldlt() {
        let mut coo = CooMatrix::new(3, 3);
        coo.push(0, 0, 4.0);
        coo.push(0, 1, 1.0);
        coo.push(1, 0, 1.0);
        coo.push(1, 1, 4.0);
        coo.push(1, 2, 1.0);
        coo.push(2, 1, 1.0);
        coo.push(2, 2, 4.0);

        let h = CscMatrix::from(&coo);

        let mut ldlt = SimplicialLDLT::<f64>::new();
        ldlt.compute(&h);

        assert_eq!(ldlt.info(), ComputationInfo::Success);

        let b = DVector::from_vec(vec![1.0, 2.0, 3.0]);
        let x = ldlt.solve(&b);

        let h_dense = DMatrix::from_vec(3, 3, vec![4.0, 1.0, 0.0, 1.0, 4.0, 1.0, 0.0, 1.0, 4.0]).transpose();
        let b_computed = &h_dense * &x;

        assert!((b_computed - b).norm() < 1e-10);
    }
}