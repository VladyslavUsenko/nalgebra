//! Sparse ordering strategies for fill-in reduction.

use nalgebra::RealField;
use crate::CscMatrix;

/// Trait for sparse ordering strategies.
pub trait SparseOrdering {
    /// Returns true if this is the natural ordering (no permutation).
    fn is_natural() -> bool;

    /// Compute the permutation for the given matrix.
    fn compute_permutation<T: RealField + Copy>(
        matrix: &CscMatrix<T>,
        assume_symmetric: bool,
        self_adjoint_view: bool,
    ) -> Vec<usize>;
}

/// Preserve the natural ordering (no permutation).
#[derive(Debug, Clone, Copy, Default)]
pub struct NaturalOrdering;

impl SparseOrdering for NaturalOrdering {
    #[inline]
    fn is_natural() -> bool {
        true
    }

    fn compute_permutation<T: RealField + Copy>(
        _matrix: &CscMatrix<T>,
        _assume_symmetric: bool,
        _self_adjoint_view: bool,
    ) -> Vec<usize> {
        Vec::new()
    }
}

/// Apply approximate minimum-degree (AMD-style) ordering.
#[derive(Debug, Clone, Copy, Default)]
pub struct AmdOrdering;

impl SparseOrdering for AmdOrdering {
    #[inline]
    fn is_natural() -> bool {
        false
    }

    fn compute_permutation<T: RealField + Copy>(
        matrix: &CscMatrix<T>,
        assume_symmetric: bool,
        self_adjoint_view: bool,
    ) -> Vec<usize> {
        if assume_symmetric {
            amd_ordering_symmetric(matrix)
        } else if self_adjoint_view {
            amd_ordering_selfadjoint_lower(matrix)
        } else {
            amd_ordering(matrix)
        }
    }
}

/// Flip an integer index for marking. Used to distinguish between different 
/// states of nodes in the graph during AMD.
fn amd_flip(i: i32) -> i32 {
    -i - 2
}

/// Clear the workspace array `w` and reset the `mark`.
/// This is used to maintain O(NNZ) complexity for marking operations.
fn cs_wclear(mut mark: i32, lemax: i32, w: &mut [i32], n: i32) -> i32 {
    let overflow = mark.checked_add(lemax).is_none_or(|v| v < 0);
    if mark < 2 || overflow {
        for val in w.iter_mut().take(n as usize) {
            if *val != 0 {
                *val = 1;
            }
        }
        mark = 2;
    }
    mark
}

/// Depth-first search for post-ordering a forest.
/// Part of the CSparse-derived minimum degree implementation.
fn cs_tdfs(
    j: i32,
    mut k: i32,
    head: &mut [i32],
    next: &[i32],
    post: &mut [i32],
    stack: &mut [i32],
) -> i32 {
    let mut top: i32 = 0;
    stack[0] = j;
    while top >= 0 {
        let p = stack[top as usize];
        let i = head[p as usize];
        if i == -1 {
            top -= 1;
            post[k as usize] = p;
            k += 1;
        } else {
            head[p as usize] = next[i as usize];
            top += 1;
            stack[top as usize] = i;
        }
    }
    k
}

/// Build the symmetric pattern of A + A^T.
/// AMD requires the symmetric pattern of the matrix.
fn build_symmetric_csc<T: RealField + Copy>(matrix: &CscMatrix<T>) -> (Vec<i32>, Vec<i32>) {
    let n = matrix.nrows();
    let col_offsets_in = matrix.col_offsets();
    let row_indices_in = matrix.row_indices();

    // 1. Build transpose pattern (At)
    let mut row_counts = vec![0usize; n];
    for &row in row_indices_in {
        row_counts[row] += 1;
    }
    let mut t_col_offsets = Vec::with_capacity(n + 1);
    t_col_offsets.push(0);
    let mut curr_offset = 0;
    for &count in &row_counts {
        curr_offset += count;
        t_col_offsets.push(curr_offset);
    }
    let mut t_row_indices = vec![0usize; row_indices_in.len()];
    let mut t_write_ptr = t_col_offsets.clone();
    for col in 0..n {
        let start = col_offsets_in[col];
        let end = col_offsets_in[col + 1];
        for &row in &row_indices_in[start..end] {
            let pos = t_write_ptr[row];
            t_row_indices[pos] = col;
            t_write_ptr[row] += 1;
        }
    }

    // 2. Count NNZ for A + At + diag
    let mut col_counts = vec![0usize; n];
    let mut mark = vec![usize::MAX; n];
    let mut nnz = 0usize;

    for col in 0..n {
        mark[col] = col;
        col_counts[col] += 1;
        nnz += 1;

        // From A
        let start = col_offsets_in[col];
        let end = col_offsets_in[col + 1];
        for &row in &row_indices_in[start..end] {
            if mark[row] != col {
                mark[row] = col;
                col_counts[col] += 1;
                nnz += 1;
            }
        }
        // From At
        let start_t = t_col_offsets[col];
        let end_t = t_col_offsets[col + 1];
        for &row in &t_row_indices[start_t..end_t] {
            if mark[row] != col {
                mark[row] = col;
                col_counts[col] += 1;
                nnz += 1;
            }
        }
    }

    let mut cp = Vec::with_capacity(n + 1);
    cp.push(0i32);
    let mut curr_cp = 0i32;
    for &count in &col_counts {
        curr_cp += count as i32;
        cp.push(curr_cp);
    }

    let mut ci = vec![0i32; nnz];
    let mut next = cp.iter().map(|&v| v as usize).collect::<Vec<_>>();
    mark.fill(usize::MAX);

    for col in 0..n {
        mark[col] = col;
        let pos = next[col];
        ci[pos] = col as i32;
        next[col] += 1;

        let start = col_offsets_in[col];
        let end = col_offsets_in[col + 1];
        for &row in &row_indices_in[start..end] {
            if mark[row] != col {
                mark[row] = col;
                let pos = next[col];
                ci[pos] = row as i32;
                next[col] += 1;
            }
        }
        let start_t = t_col_offsets[col];
        let end_t = t_col_offsets[col + 1];
        for &row in &t_row_indices[start_t..end_t] {
            if mark[row] != col {
                mark[row] = col;
                let pos = next[col];
                ci[pos] = row as i32;
                next[col] += 1;
            }
        }
    }

    (cp, ci)
}


/// Approximate Minimum Degree (AMD) ordering algorithm.
///
/// This implementation is based on Eigen's `SimplicialCholesky` and Timothy Davis's CSparse.
/// It implements the AMD algorithm described in:
/// "The Approximate Minimum Degree Ordering Algorithm", P. R. Amestoy, T. A. Davis, and I. S. Duff, 
/// SIAM J. Matrix Anal. Appl. Vol. 17, No. 4, pp. 886-905, 1996.
///
/// The algorithm greedily picks the node with the minimum approximate degree in the quotient 
/// graph representation to reduce fill-in during Cholesky factorization.
fn minimum_degree_ordering(mut cp: Vec<i32>, mut ci: Vec<i32>, n: usize) -> Vec<usize> {
    use std::cmp::{max, min};

    let n_i32 = n as i32;
    if n == 0 {
        return Vec::new();
    }

    // Determine dense row threshold. Rows with more than `dense` entries are ordered last.
    let mut dense = (10.0 * (n as f64).sqrt()) as i32;
    if dense < 16 {
        dense = 16;
    }
    let n_minus_2 = n_i32 - 2;
    if dense > n_minus_2 {
        dense = n_minus_2;
    }
    if dense < 0 {
        dense = 0;
    }

    let cnz = ci.len() as i32;
    let t = cnz + cnz / 5 + 2 * n_i32;
    ci.resize(t as usize, 0);

    let mut perm = vec![0i32; n + 1];
    let wlen = 8 * (n + 1);
    let mut w = vec![0i32; wlen];
    let (len, rest) = w.split_at_mut(n + 1);
    let (nv, rest) = rest.split_at_mut(n + 1);
    let (next, rest) = rest.split_at_mut(n + 1);
    let (head, rest) = rest.split_at_mut(n + 1);
    let (elen, rest) = rest.split_at_mut(n + 1);
    let (degree, rest) = rest.split_at_mut(n + 1);
    let (wmark, rest) = rest.split_at_mut(n + 1);
    let (hhead, _) = rest.split_at_mut(n + 1);
    let last = &mut perm;
    let cp = cp.as_mut_slice();
    let ci = ci.as_mut_slice();

    // Initialization
    for k in 0..n {
        len[k] = cp[k + 1] - cp[k];
    }
    len[n] = 0;

    let nzmax = t;
    for i in 0..=n {
        head[i] = -1;
        last[i] = -1;
        next[i] = -1;
        hhead[i] = -1;
        nv[i] = 1;
        wmark[i] = 1;
        elen[i] = 0;
        degree[i] = len[i];
    }

    let mut mark = cs_wclear(0, 0, wmark, n_i32);
    let mut nel: i32 = 0;

    // Detect dense rows and isolated nodes
    for i in 0..n {
        let i_usize = i;
        let mut has_diag = false;
        let mut p = cp[i_usize];
        let pend = cp[i_usize + 1];
        while p < pend {
            if ci[p as usize] == i as i32 {
                has_diag = true;
                break;
            }
            p += 1;
        }

        let d = degree[i_usize];
        if d == 1 && has_diag {
            elen[i_usize] = -2;
            nel += 1;
            cp[i_usize] = -1;
            wmark[i_usize] = 0;
        } else if d > dense || !has_diag {
            nv[i_usize] = 0;
            elen[i_usize] = -1;
            nel += 1;
            cp[i_usize] = amd_flip(n_i32);
            nv[n] += 1;
        } else {
            let d_usize = d as usize;
            if head[d_usize] != -1 {
                last[head[d_usize] as usize] = i as i32;
            }
            next[i_usize] = head[d_usize];
            head[d_usize] = i as i32;
        }
    }

    elen[n] = -2;
    cp[n] = -1;
    wmark[n] = 0;

    let mut mindeg: i32 = 0;
    let mut lemax: i32 = 0;
    let mut cnz_i32 = cnz;

    // Main loop: elimination
    while nel < n_i32 {
        // 1. Pick node with minimum degree
        let mut k: i32 = -1;
        while mindeg < n_i32 {
            k = head[mindeg as usize];
            if k != -1 {
                break;
            }
            mindeg += 1;
        }
        if k == -1 {
            break;
        }

        let k_usize = k as usize;
        if next[k_usize] != -1 {
            last[next[k_usize] as usize] = -1;
        }
        head[mindeg as usize] = next[k_usize];
        let elenk = elen[k_usize];
        let mut nvk = nv[k_usize];
        nel += nvk;

        // Garbage collection if space is exhausted
        if elenk > 0 && cnz_i32 + mindeg >= nzmax {
            for j in 0..n {
                let j_usize = j;
                let p = cp[j_usize];
                if p >= 0 {
                    cp[j_usize] = ci[p as usize];
                    ci[p as usize] = amd_flip(j as i32);
                }
            }
            let mut q: i32 = 0;
            let mut p: i32 = 0;
            while p < cnz_i32 {
                let j = amd_flip(ci[p as usize]);
                p += 1;
                if j >= 0 {
                    let j_usize = j as usize;
                    ci[q as usize] = cp[j_usize];
                    cp[j_usize] = q;
                    q += 1;
                    let mut k3 = 0;
                    while k3 < len[j_usize] - 1 {
                        ci[q as usize] = ci[p as usize];
                        q += 1;
                        p += 1;
                        k3 += 1;
                    }
                }
            }
            cnz_i32 = q;
        }

        // 2. Form new element (supernode)
        let mut dk: i32 = 0;
        nv[k_usize] = -nvk;
        let mut p = cp[k_usize];
        let pk1 = if elenk == 0 { p } else { cnz_i32 };
        let mut pk2 = pk1;

        let mut k1: i32 = 1;
        while k1 <= elenk + 1 {
            let (e, mut pj, ln) = if k1 > elenk {
                let ln = len[k_usize] - elenk;
                (k, p, ln)
            } else {
                let e = ci[p as usize];
                p += 1;
                let ln = len[e as usize];
                (e, cp[e as usize], ln)
            };

            let mut k2: i32 = 1;
            while k2 <= ln {
                let i = ci[pj as usize];
                let i_usize = i as usize;
                pj += 1;
                let nvi = nv[i_usize];
                if nvi <= 0 {
                    k2 += 1;
                    continue;
                }
                dk += nvi;
                nv[i_usize] = -nvi;
                ci[pk2 as usize] = i;
                pk2 += 1;
                if next[i_usize] != -1 {
                    last[next[i_usize] as usize] = last[i_usize];
                }
                if last[i_usize] != -1 {
                    next[last[i_usize] as usize] = next[i_usize];
                } else {
                    head[degree[i_usize] as usize] = next[i_usize];
                }
                k2 += 1;
            }
            if e != k {
                let e_usize = e as usize;
                cp[e_usize] = amd_flip(k);
                wmark[e_usize] = 0;
            }
            k1 += 1;
        }

        if elenk != 0 {
            cnz_i32 = pk2;
        }
        degree[k_usize] = dk;
        cp[k_usize] = pk1;
        len[k_usize] = pk2 - pk1;
        elen[k_usize] = -2;

        // 3. Update degrees (approximate)
        mark = cs_wclear(mark, lemax, wmark, n_i32);
        let mut pk = pk1;
        while pk < pk2 {
            let i = ci[pk as usize];
            let i_usize = i as usize;
            pk += 1;
            let eln = elen[i_usize];
            if eln <= 0 {
                continue;
            }
            let nvi = -nv[i_usize];
            let wnvi = mark - nvi;
            let mut p_scan = cp[i_usize];
            let pend = cp[i_usize] + eln - 1;
            while p_scan <= pend {
                let e = ci[p_scan as usize];
                let e_usize = e as usize;
                if wmark[e_usize] >= mark {
                    wmark[e_usize] -= nvi;
                } else if wmark[e_usize] != 0 {
                    wmark[e_usize] = degree[e_usize] + wnvi;
                }
                p_scan += 1;
            }
        }

        pk = pk1;
        while pk < pk2 {
            let i = ci[pk as usize];
            let i_usize = i as usize;
            pk += 1;
            let p1 = cp[i_usize];
            let p2 = p1 + elen[i_usize] - 1;
            let mut pn = p1;
            let mut h: i32 = 0;
            let mut d: i32 = 0;
            let mut p_scan = p1;
            while p_scan <= p2 {
                let e = ci[p_scan as usize];
                let e_usize = e as usize;
                if wmark[e_usize] != 0 {
                    let dext = wmark[e_usize] - mark;
                    if dext > 0 {
                        d += dext;
                        ci[pn as usize] = e;
                        pn += 1;
                        h += e;
                    } else {
                        cp[e_usize] = amd_flip(k);
                        wmark[e_usize] = 0;
                    }
                }
                p_scan += 1;
            }
            elen[i_usize] = pn - p1 + 1;
            let p3 = pn;
            let p4 = p1 + len[i_usize];
            p_scan = p2 + 1;
            while p_scan < p4 {
                let j = ci[p_scan as usize];
                let j_usize = j as usize;
                let nvj = nv[j_usize];
                if nvj > 0 {
                    d += nvj;
                    ci[pn as usize] = j;
                    pn += 1;
                    h += j;
                }
                p_scan += 1;
            }
            if d == 0 {
                cp[i_usize] = amd_flip(k);
                let nvi = -nv[i_usize];
                dk -= nvi;
                nvk += nvi;
                nel += nvi;
                nv[i_usize] = 0;
                elen[i_usize] = -1;
            } else {
                degree[i_usize] = min(degree[i_usize], d);
                ci[pn as usize] = ci[p3 as usize];
                ci[p3 as usize] = ci[p1 as usize];
                ci[p1 as usize] = k;
                len[i_usize] = pn - p1 + 1;
                h %= n_i32;
                next[i_usize] = hhead[h as usize];
                hhead[h as usize] = i;
                last[i_usize] = h;
            }
        }

        degree[k_usize] = dk;
        lemax = max(lemax, dk);
        mark = cs_wclear(mark + lemax, lemax, wmark, n_i32);

        // Supernode detection (Massive node elimination)
        pk = pk1;
        while pk < pk2 {
            let mut i = ci[pk as usize];
            let i_usize = i as usize;
            pk += 1;
            if nv[i_usize] >= 0 {
                continue;
            }
            let h = last[i_usize];
            i = hhead[h as usize];
            hhead[h as usize] = -1;
            let mut i_scan = i;
            while i_scan != -1 {
                let i_scan_usize = i_scan as usize;
                if next[i_scan_usize] == -1 {
                    break;
                }
                let ln = len[i_scan_usize];
                let eln = elen[i_scan_usize];
                let mut p_scan = cp[i_scan_usize] + 1;
                let pend = cp[i_scan_usize] + ln - 1;
                while p_scan <= pend {
                    let idx = ci[p_scan as usize] as usize;
                    wmark[idx] = mark;
                    p_scan += 1;
                }
                let mut jlast = i_scan;
                let mut j = next[i_scan_usize];
                while j != -1 {
                    let j_usize = j as usize;
                    let mut ok = (len[j_usize] == ln) && (elen[j_usize] == eln);
                    let mut p_scan_j = cp[j_usize] + 1;
                    let pend_j = cp[j_usize] + ln - 1;
                    while ok && p_scan_j <= pend_j {
                        let idx = ci[p_scan_j as usize] as usize;
                        if wmark[idx] != mark {
                            ok = false;
                        }
                        p_scan_j += 1;
                    }
                    if ok {
                        cp[j_usize] = amd_flip(i_scan);
                        nv[i_scan_usize] += nv[j_usize];
                        nv[j_usize] = 0;
                        elen[j_usize] = -1;
                        j = next[j_usize];
                        next[jlast as usize] = j;
                    } else {
                        jlast = j;
                        j = next[j_usize];
                    }
                }
                i_scan = next[i_scan_usize];
                mark += 1;
            }
        }

        // Finalize element and update degree buckets
        let mut p_out = pk1;
        pk = pk1;
        while pk < pk2 {
            let i = ci[pk as usize];
            let i_usize = i as usize;
            pk += 1;
            let nvi = -nv[i_usize];
            if nvi <= 0 {
                continue;
            }
            nv[i_usize] = nvi;
            let mut d = degree[i_usize] + dk - nvi;
            d = min(d, n_i32 - nel - nvi);
            if head[d as usize] != -1 {
                last[head[d as usize] as usize] = i;
            }
            next[i_usize] = head[d as usize];
            last[i_usize] = -1;
            head[d as usize] = i;
            mindeg = min(mindeg, d);
            degree[i_usize] = d;
            ci[p_out as usize] = i;
            p_out += 1;
        }
        nv[k_usize] = nvk;
        len[k_usize] = p_out - pk1;
        if len[k_usize] == 0 {
            cp[k_usize] = -1;
            wmark[k_usize] = 0;
        }
        if elenk != 0 {
            cnz_i32 = p_out;
        }
    }

    // Reconstruct permutation from elimination forest
    for val in cp.iter_mut().take(n) {
        *val = amd_flip(*val);
    }
    for val in head.iter_mut().take(n + 1) {
        *val = -1;
    }
    for j in (0..=n).rev() {
        if nv[j] > 0 {
            continue;
        }
        let parent = cp[j];
        debug_assert!(parent >= 0, "AMD ordering produced invalid parent index");
        if parent >= 0 {
            next[j] = head[parent as usize];
            head[parent as usize] = j as i32;
        }
    }
    for e in (0..=n).rev() {
        if nv[e] <= 0 {
            continue;
        }
        if cp[e] != -1 {
            let parent = cp[e];
            next[e] = head[parent as usize];
            head[parent as usize] = e as i32;
        }
    }

    let mut k: i32 = 0;
    for (i, &val) in cp.iter().enumerate().take(n + 1) {
        if val == -1 {
            k = cs_tdfs(i as i32, k, head, next, &mut perm, wmark);
        }
    }

    perm.truncate(n);
    perm.into_iter().map(|v| v as usize).collect()
}

fn build_csc_with_diag<T: RealField + Copy>(matrix: &CscMatrix<T>) -> (Vec<i32>, Vec<i32>) {
    let n = matrix.nrows();
    let col_offsets = matrix.col_offsets();
    let row_indices = matrix.row_indices();

    let mut col_counts = vec![0usize; n];
    let mut nnz = 0usize;

    for col in 0..n {
        let mut has_diag = false;
        let start = col_offsets[col];
        let end = col_offsets[col + 1];
        for &row in &row_indices[start..end] {
            if row == col {
                has_diag = true;
            }
            col_counts[col] += 1;
            nnz += 1;
        }
        if !has_diag {
            col_counts[col] += 1;
            nnz += 1;
        }
    }

    let mut cp = Vec::with_capacity(n + 1);
    cp.push(0i32);
    let mut curr_cp = 0i32;
    for &count in &col_counts {
        curr_cp += count as i32;
        cp.push(curr_cp);
    }

    let mut ci = vec![0i32; nnz];
    let mut write_ptr = cp.iter().map(|&v| v as usize).collect::<Vec<_>>();
    for col in 0..n {
        let mut has_diag = false;
        let start = col_offsets[col];
        let end = col_offsets[col + 1];
        for &row in &row_indices[start..end] {
            if row == col {
                has_diag = true;
            }
            let pos = write_ptr[col];
            ci[pos] = row as i32;
            write_ptr[col] += 1;
        }
        if !has_diag {
            let pos = write_ptr[col];
            ci[pos] = col as i32;
            write_ptr[col] += 1;
        }
    }

    (cp, ci)
}

fn build_symmetric_csc_lower<T: RealField + Copy>(matrix: &CscMatrix<T>) -> (Vec<i32>, Vec<i32>) {
    let n = matrix.nrows();
    let col_offsets = matrix.col_offsets();
    let row_indices = matrix.row_indices();

    let mut col_counts = vec![0usize; n];
    let mut has_diag = vec![false; n];
    let mut nnz = 0usize;

    for col in 0..n {
        let start = col_offsets[col];
        let end = col_offsets[col + 1];
        for &row in &row_indices[start..end] {
            if row < col {
                continue;
            }
            col_counts[col] += 1;
            nnz += 1;
            if row != col {
                col_counts[row] += 1;
                nnz += 1;
            } else {
                has_diag[col] = true;
            }
        }
    }

    for col in 0..n {
        if !has_diag[col] {
            col_counts[col] += 1;
            nnz += 1;
        }
    }

    let mut cp = Vec::with_capacity(n + 1);
    cp.push(0i32);
    let mut curr_cp = 0i32;
    for &count in &col_counts {
        curr_cp += count as i32;
        cp.push(curr_cp);
    }

    let mut ci = vec![0i32; nnz];
    let mut write_ptr = cp.iter().map(|&v| v as usize).collect::<Vec<_>>();

    for col in 0..n {
        let start = col_offsets[col];
        let end = col_offsets[col + 1];
        for &row in &row_indices[start..end] {
            if row < col {
                continue;
            }
            let pos = write_ptr[col];
            ci[pos] = row as i32;
            write_ptr[col] += 1;

            if row != col {
                let pos_sym = write_ptr[row];
                ci[pos_sym] = col as i32;
                write_ptr[row] += 1;
            }
        }

        if !has_diag[col] {
            let pos = write_ptr[col];
            ci[pos] = col as i32;
            write_ptr[col] += 1;
        }
    }

    (cp, ci)
}


/// Compute an AMD ordering assuming the input already stores the symmetric pattern.
pub fn amd_ordering_symmetric<T: RealField + Copy>(matrix: &CscMatrix<T>) -> Vec<usize> {
    let n = matrix.nrows();
    assert_eq!(n, matrix.ncols(), "Matrix must be square");
    assert!(n <= i32::MAX as usize, "Matrix too large for AMD ordering");

    let (cp, ci) = build_csc_with_diag(matrix);
    minimum_degree_ordering(cp, ci, n)
}

/// Compute an AMD ordering for a self-adjoint matrix stored in the lower triangle.
pub fn amd_ordering_selfadjoint_lower<T: RealField + Copy>(matrix: &CscMatrix<T>) -> Vec<usize> {
    let n = matrix.nrows();
    assert_eq!(n, matrix.ncols(), "Matrix must be square");
    assert!(n <= i32::MAX as usize, "Matrix too large for AMD ordering");

    let (cp, ci) = build_symmetric_csc_lower(matrix);
    minimum_degree_ordering(cp, ci, n)
}

/// Compute an AMD ordering using Eigen's minimum degree algorithm.
///
/// This matches Eigen's behavior by building the symmetric pattern and running
/// the CSparse-derived minimum degree ordering from `Amd.h`.
pub fn amd_ordering<T: RealField + Copy>(matrix: &CscMatrix<T>) -> Vec<usize> {
    let n = matrix.nrows();
    assert_eq!(n, matrix.ncols(), "Matrix must be square");
    assert!(n <= i32::MAX as usize, "Matrix too large for AMD ordering");

    let (cp, ci) = build_symmetric_csc(matrix);
    minimum_degree_ordering(cp, ci, n)
}

#[cfg(test)]
mod tests {
    use super::amd_ordering;
    use crate::{CooMatrix, CscMatrix};

    fn assert_is_permutation(perm: &[usize], n: usize) {
        assert_eq!(perm.len(), n);
        let mut seen = vec![false; n];
        for &p in perm {
            assert!(p < n);
            assert!(!seen[p]);
            seen[p] = true;
        }
    }

    #[test]
    fn test_amd_ordering_empty() {
        let coo: CooMatrix<f64> = CooMatrix::new(0, 0);
        let a = CscMatrix::from(&coo);
        let perm = amd_ordering(&a);
        assert_eq!(perm.len(), 0);
    }

    #[test]
    fn test_amd_ordering_identity() {
        let mut coo = CooMatrix::new(4, 4);
        for i in 0..4 {
            coo.push(i, i, 1.0);
        }
        let a = CscMatrix::from(&coo);
        let perm = amd_ordering(&a);
        assert_is_permutation(&perm, 4);
    }

    #[test]
    fn test_amd_ordering_non_symmetric() {
        let mut coo = CooMatrix::new(5, 5);
        coo.push(0, 1, 1.0);
        coo.push(2, 0, 2.0);
        coo.push(3, 2, 3.0);
        coo.push(4, 1, 4.0);
        coo.push(1, 4, 5.0);
        let a = CscMatrix::from(&coo);
        let perm = amd_ordering(&a);
        assert_is_permutation(&perm, 5);
    }
}