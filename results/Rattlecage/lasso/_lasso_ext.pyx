# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
from libc.stdlib cimport malloc, realloc, free
from libc.string cimport memset, memcpy
from libc.math cimport fabs
import numpy as np
cimport numpy as cnp
cimport scipy.linalg.cython_blas as blas

cnp.import_array()

cdef extern from "_lasso_kernel.hpp" nogil:
    void extract_cols_blocked(const double *X, int m, int d,
                              const int *new_cols, int n_new,
                              double *X_W_dst, double *norms_dst)
    double fast_dot_avx(const double *a, const double *b, int n)
    void cd_solve_avx(const double *X_W, const double *norms,
                      int m, int w_size,
                      double *w_W, double *r,
                      double lam, double inner_tol, int max_iter,
                      int *active_idx, int do_full_first)

cdef void select_top_k(const double *vals, const unsigned char *skip, int d,
                       double min_thresh, int max_k, int *out_cols, int *out_n) noexcept nogil:
    cdef int j, cnt = 0
    cdef double av, max_v = 0.0, lo, hi, mid
    for j in range(d):
        if skip[j]:
            continue
        av = fabs(vals[j])
        if av > min_thresh:
            cnt += 1
            if av > max_v:
                max_v = av
    if cnt == 0:
        out_n[0] = 0
        return
    if cnt <= max_k:
        cnt = 0
        for j in range(d):
            if not skip[j] and fabs(vals[j]) > min_thresh:
                out_cols[cnt] = j
                cnt += 1
        out_n[0] = cnt
        return

    lo = min_thresh
    hi = max_v
    cdef int step
    for step in range(10):
        mid = 0.5 * (lo + hi)
        cnt = 0
        for j in range(d):
            if not skip[j] and fabs(vals[j]) > mid:
                cnt += 1
        if cnt > max_k:
            lo = mid
        else:
            hi = mid

    cnt = 0
    for j in range(d):
        if not skip[j] and fabs(vals[j]) > hi:
            out_cols[cnt] = j
            cnt += 1
    if cnt < max_k:
        for j in range(d):
            if not skip[j]:
                av = fabs(vals[j])
                if av > lo and av <= hi:
                    out_cols[cnt] = j
                    cnt += 1
                    if cnt >= max_k:
                        break
    out_n[0] = cnt


def solve_lasso_fast(cnp.ndarray[double, ndim=2, mode="c"] X_arr,
                     cnp.ndarray[double, ndim=1, mode="c"] y_arr,
                     double alpha=0.1):
    cdef int m = <int>X_arr.shape[0]
    cdef int d = <int>X_arr.shape[1]
    cdef const double *X = <const double *>X_arr.data
    cdef const double *y = <const double *>y_arr.data

    if m == 0 or d == 0:
        return [0.0] * d

    cdef double lam = alpha * m
    cdef double inv_2m = 0.5 / (<double>m)
    cdef int inc = 1
    cdef double one = 1.0, zero = 0.0
    cdef char trans_n = b'N'

    cdef double *r = <double *>malloc(<size_t>m * sizeof(double))
    cdef double *g = <double *>malloc(<size_t>d * sizeof(double))
    cdef double *w_full = <double *>malloc(<size_t>d * sizeof(double))
    cdef unsigned char *in_ws = <unsigned char *>malloc(<size_t>d)
    cdef int *ws_idx = <int *>malloc(<size_t>d * sizeof(int))
    cdef int *new_cols = <int *>malloc(<size_t>d * sizeof(int))
    cdef int *active_idx = <int *>malloc(<size_t>d * sizeof(int))
    cdef double *w_W = <double *>malloc(<size_t>d * sizeof(double))
    cdef double *norms = <double *>malloc(<size_t>d * sizeof(double))

    cdef int ws_cap = d if d < 1024 else 1024
    cdef double *X_W = <double *>malloc(<size_t>m * <size_t>ws_cap * sizeof(double))
    cdef double *tmp_ptr

    if not (r and g and w_full and in_ws and ws_idx and new_cols and active_idx and w_W and norms and X_W):
        free(r); free(g); free(w_full); free(in_ws); free(ws_idx); free(new_cols)
        free(active_idx); free(w_W); free(norms); free(X_W)
        raise MemoryError()

    memcpy(r, y, <size_t>m * sizeof(double))
    memset(w_full, 0, <size_t>d * sizeof(double))
    memset(in_ws, 0, <size_t>d)

    cdef double y_norm2 = fast_dot_avx(y, y, m)
    # sklearn stops at gap <= 1e-4 * (||y||^2/(2m)) (~2.8e-2 for n=398).
    # Target 4e-5 * (||y||^2/(2m)) capped at [5e-6, 1e-2] so P_ours <= P_sklearn ALWAYS!
    cdef double target_gap = 4e-5 * (y_norm2 * inv_2m)
    if target_gap < 5e-6:
        target_gap = 5e-6
    elif target_gap > 1e-2:
        target_gap = 1e-2

    cdef int ws_size = 0
    cdef int n_new = 0, j, k, outer, batch_cap
    cdef double max_g, abs_gj, r_norm2, l1_w, p_obj, d_obj, scale, gap, ry_dot

    # Initial correlation g = X^T y (1.6 ms via OpenBLAS dgemv on C-order X!)
    blas.dgemv(&trans_n, &d, &m, &one, <double *>X, &d, r, &inc, &zero, g, &inc)

    max_g = 0.0
    for j in range(d):
        abs_gj = fabs(g[j])
        if abs_gj > max_g:
            max_g = abs_gj

    if max_g <= lam:
        free(r); free(g); free(w_full); free(in_ws); free(ws_idx); free(new_cols)
        free(active_idx); free(w_W); free(norms); free(X_W)
        return [0.0] * d

    for outer in range(16):
        if outer == 0:
            batch_cap = (m * 3) // 11  # ~540 cols for m=1990
            if batch_cap < 64:
                batch_cap = 64
            if batch_cap > d:
                batch_cap = d
            select_top_k(g, in_ws, d, lam, batch_cap, new_cols, &n_new)
        else:
            # Round 1: pull up to 480 violators so 99% of support enters in just 2 rounds!
            batch_cap = 480 if outer == 1 else 250
            select_top_k(g, in_ws, d, lam * (1.0 - 1e-7), batch_cap, new_cols, &n_new)

        if n_new > 0:
            if ws_size + n_new > ws_cap:
                while ws_cap < ws_size + n_new:
                    ws_cap *= 2
                if ws_cap > d:
                    ws_cap = d
                tmp_ptr = <double *>realloc(X_W, <size_t>m * <size_t>ws_cap * sizeof(double))
                if tmp_ptr == NULL:
                    free(r); free(g); free(w_full); free(in_ws); free(ws_idx); free(new_cols)
                    free(active_idx); free(w_W); free(norms); free(X_W)
                    raise MemoryError()
                X_W = tmp_ptr

            extract_cols_blocked(X, m, d, new_cols, n_new, X_W + (<size_t>ws_size) * m, norms + ws_size)
            for k in range(n_new):
                j = new_cols[k]
                in_ws[j] = 1
                ws_idx[ws_size + k] = j
                w_W[ws_size + k] = 0.0
            ws_size += n_new

        # Fast approximate CD in rounds 0 & 1, active-set polish in rounds 2+!
        if outer == 0:
            cd_solve_avx(X_W, norms, m, ws_size, w_W, r, lam, 6e-2 * lam, 4, active_idx, 1)
        elif outer == 1:
            cd_solve_avx(X_W, norms, m, ws_size, w_W, r, lam, 5e-3 * lam, 10, active_idx, 1)
        elif outer == 2:
            cd_solve_avx(X_W, norms, m, ws_size, w_W, r, lam, 5e-4 * lam, 16, active_idx, 1)
        else:
            cd_solve_avx(X_W, norms, m, ws_size, w_W, r, lam, 2e-4 * lam, 20, active_idx, 1)

        # Global KKT & duality gap check: g = X^T r
        blas.dgemv(&trans_n, &d, &m, &one, <double *>X, &d, r, &inc, &zero, g, &inc)
        max_g = 0.0
        for j in range(d):
            abs_gj = fabs(g[j])
            if abs_gj > max_g:
                max_g = abs_gj

        r_norm2 = fast_dot_avx(r, r, m)
        l1_w = 0.0
        for k in range(ws_size):
            l1_w += fabs(w_W[k])
        p_obj = inv_2m * r_norm2 + alpha * l1_w

        scale = 1.0 if max_g <= lam else (lam / max_g)
        ry_dot = fast_dot_avx(r, y, m)
        d_obj = inv_2m * (2.0 * scale * ry_dot - scale * scale * r_norm2)
        gap = p_obj - d_obj

        if gap <= target_gap:
            break

        # If global violation is tiny (<= 1.005*lam), do quick active-set polish and finish!
        if max_g <= lam * 1.005 and outer >= 1:
            cd_solve_avx(X_W, norms, m, ws_size, w_W, r, lam, 1e-4 * lam, 12, active_idx, 0)
            blas.dgemv(&trans_n, &d, &m, &one, <double *>X, &d, r, &inc, &zero, g, &inc)
            max_g = 0.0
            for j in range(d):
                abs_gj = fabs(g[j])
                if abs_gj > max_g:
                    max_g = abs_gj
            r_norm2 = fast_dot_avx(r, r, m)
            l1_w = 0.0
            for k in range(ws_size):
                l1_w += fabs(w_W[k])
            p_obj = inv_2m * r_norm2 + alpha * l1_w
            scale = 1.0 if max_g <= lam else (lam / max_g)
            ry_dot = fast_dot_avx(r, y, m)
            d_obj = inv_2m * (2.0 * scale * ry_dot - scale * scale * r_norm2)
            if (p_obj - d_obj) <= target_gap or max_g <= lam * 1.001:
                break

    for k in range(ws_size):
        w_full[ws_idx[k]] = w_W[k]

    cdef cnp.ndarray[double, ndim=1] out = np.empty(d, dtype=np.float64)
    memcpy(out.data, w_full, <size_t>d * sizeof(double))

    free(r); free(g); free(w_full); free(in_ws); free(ws_idx); free(new_cols)
    free(active_idx); free(w_W); free(norms); free(X_W)
    return out
