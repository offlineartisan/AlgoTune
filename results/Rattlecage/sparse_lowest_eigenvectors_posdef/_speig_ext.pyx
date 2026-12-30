# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
from libc.stdlib cimport malloc, free
from libc.string cimport memcpy, memset
from libc.math cimport fabs, sqrt, sin
import numpy as np
cimport numpy as cnp
cimport scipy.linalg.cython_blas as blas
cimport scipy.linalg.cython_lapack as lapack

cnp.import_array()

cdef void csr_spmv_fast(
    const double *data, const int *indices, const int *indptr, int n,
    const double *x, double *y
) noexcept nogil:
    """
    Zero-copy full CSR SpMV with 4-way unrolled inner accumulation (hides FMA latency, zero scattered writes!).
    """
    cdef int i, p, ps, pe, pe4
    cdef double s0, s1, s2, s3
    for i in range(n):
        ps = indptr[i]
        pe = indptr[i + 1]
        pe4 = ps + ((pe - ps) & ~3)
        s0 = 0.0; s1 = 0.0; s2 = 0.0; s3 = 0.0
        p = ps
        while p < pe4:
            s0 += data[p]     * x[indices[p]]
            s1 += data[p + 1] * x[indices[p + 1]]
            s2 += data[p + 2] * x[indices[p + 2]]
            s3 += data[p + 3] * x[indices[p + 3]]
            p += 4
        s0 = (s0 + s1) + (s2 + s3)
        while p < pe:
            s0 += data[p] * x[indices[p]]
            p += 1
        y[i] = s0


def trlan_smallest_spd(
    cnp.ndarray[double, ndim=1, mode="c"] data_arr,
    cnp.ndarray[int, ndim=1, mode="c"] indices_arr,
    cnp.ndarray[int, ndim=1, mode="c"] indptr_arr,
    int n,
    int k,
    int ncv=30,
    int max_restarts=150,
    double tol=3e-4,
):
    """
    Fast zero-copy Thick-Restart Lanczos (TRLan) with 4-way unrolled CSR SpMV
    and DGKS selective 2nd-pass reorthogonalization!
    """
    cdef const double *data = <const double *>data_arr.data
    cdef const int *indices = <const int *>indices_arr.data
    cdef const int *indptr = <const int *>indptr_arr.data

    if ncv < 2 * k + 10:
        ncv = 2 * k + 10
    if ncv >= n:
        ncv = n - 1
    cdef int k_keep = k + 5
    if k_keep >= ncv - 6:
        k_keep = k + 2
    if k_keep >= ncv - 1:
        return None

    cdef double *Q = <double *>malloc((<size_t>n) * (<size_t>(ncv + 1)) * sizeof(double))
    cdef double *Q_tmp = <double *>malloc((<size_t>n) * (<size_t>k_keep) * sizeof(double))
    cdef double *v = <double *>malloc((<size_t>n) * sizeof(double))
    cdef double *H = <double *>malloc((<size_t>ncv) * (<size_t>ncv) * sizeof(double))
    cdef double *eig_w = <double *>malloc((<size_t>ncv) * sizeof(double))
    cdef double *h_proj = <double *>malloc((<size_t>(ncv + 1)) * sizeof(double))
    cdef double *res_coupl = <double *>malloc((<size_t>k_keep) * sizeof(double))
    cdef int lwork = 1 + 6 * ncv + 2 * ncv * ncv + 256
    cdef int liwork = 3 + 5 * ncv + 64
    cdef double *work = <double *>malloc((<size_t>lwork) * sizeof(double))
    cdef int *iwork = <int *>malloc((<size_t>liwork) * sizeof(int))

    if not (Q and Q_tmp and v and H and eig_w and h_proj and res_coupl and work and iwork):
        free(Q); free(Q_tmp); free(v); free(H); free(eig_w)
        free(h_proj); free(res_coupl); free(work); free(iwork)
        raise MemoryError()

    # Initial unit vector weighted by 1/diag (amplifies lowest-eigenvalue subspace!)
    cdef int i, p, ps, pe
    cdef double nrm = 0.0, dval, diag_i
    for i in range(n):
        diag_i = 1.0
        ps = indptr[i]; pe = indptr[i + 1]
        for p in range(ps, pe):
            if indices[p] == i:
                diag_i = data[p] if data[p] > 1.0 else 1.0
                break
        dval = sin(1.61803398875 * (i + 1) + 0.17 * ((i * i) % 89)) / diag_i
        Q[i] = dval
        nrm += dval * dval
    nrm = 1.0 / sqrt(nrm)
    for i in range(n):
        Q[i] *= nrm

    cdef char trans_n = b'N', trans_t = b'T', jobz_v = b'V', uplo_u = b'U'
    cdef double one = 1.0, zero = 0.0, neg_one = -1.0
    cdef int inc = 1, info = 0
    cdef int start_j = 0, restart, cur_j, m_dim, c
    cdef double alpha_j, beta_j, max_rel_res, r_c, lam_c, inv_b, v_nrm
    cdef double *q_cur
    cdef double *q_next
    cdef int converged = 0

    memset(H, 0, (<size_t>ncv) * (<size_t>ncv) * sizeof(double))

    for restart in range(max_restarts):
        for cur_j in range(start_j, ncv):
            q_cur = Q + (<size_t>cur_j) * n
            csr_spmv_fast(data, indices, indptr, n, q_cur, v)

            # DGKS Selective 2-pass CGS reorthogonalization
            m_dim = cur_j + 1
            v_nrm = blas.dnrm2(&n, v, &inc)
            blas.dgemv(&trans_t, &n, &m_dim, &one, Q, &n, v, &inc, &zero, h_proj, &inc)
            alpha_j = h_proj[cur_j]
            blas.dgemv(&trans_n, &n, &m_dim, &neg_one, Q, &n, h_proj, &inc, &one, v, &inc)

            beta_j = blas.dnrm2(&n, v, &inc)
            if beta_j < 0.7071 * v_nrm:
                blas.dgemv(&trans_t, &n, &m_dim, &one, Q, &n, v, &inc, &zero, h_proj, &inc)
                alpha_j += h_proj[cur_j]
                blas.dgemv(&trans_n, &n, &m_dim, &neg_one, Q, &n, h_proj, &inc, &one, v, &inc)
                beta_j = blas.dnrm2(&n, v, &inc)

            H[(<size_t>cur_j) * ncv + cur_j] = alpha_j
            if cur_j + 1 < ncv:
                H[(<size_t>cur_j) * ncv + (cur_j + 1)] = beta_j
                H[(<size_t>(cur_j + 1)) * ncv + cur_j] = beta_j

            q_next = Q + (<size_t>(cur_j + 1)) * n
            if beta_j > 1e-13:
                inv_b = 1.0 / beta_j
                for i in range(n):
                    q_next[i] = v[i] * inv_b
            else:
                for i in range(n):
                    v[i] = sin(2.718281828 * (i + 1 + cur_j * 13 + restart * 31))
                blas.dgemv(&trans_t, &n, &m_dim, &one, Q, &n, v, &inc, &zero, h_proj, &inc)
                blas.dgemv(&trans_n, &n, &m_dim, &neg_one, Q, &n, h_proj, &inc, &one, v, &inc)
                nrm = blas.dnrm2(&n, v, &inc)
                inv_b = 1.0 / (nrm if nrm > 1e-14 else 1.0)
                for i in range(n):
                    q_next[i] = v[i] * inv_b
                beta_j = 0.0

        info = 0
        lapack.dsyevd(&jobz_v, &uplo_u, &ncv, H, &ncv, eig_w, work, &lwork, iwork, &liwork, &info)
        if info != 0:
            break

        max_rel_res = 0.0
        for c in range(k):
            r_c = fabs(beta_j * H[(<size_t>c) * ncv + (ncv - 1)])
            lam_c = fabs(eig_w[c])
            dval = r_c / (lam_c if lam_c > 1.0 else 1.0)
            if dval > max_rel_res:
                max_rel_res = dval

        if max_rel_res <= tol:
            converged = 1
            break

        blas.dgemm(&trans_n, &trans_n, &n, &k_keep, &ncv, &one, Q, &n, H, &ncv, &zero, Q_tmp, &n)
        for c in range(k_keep):
            res_coupl[c] = beta_j * H[(<size_t>c) * ncv + (ncv - 1)]

        memcpy(Q, Q_tmp, (<size_t>n) * (<size_t>k_keep) * sizeof(double))
        memcpy(Q + (<size_t>k_keep) * n, Q + (<size_t>ncv) * n, (<size_t>n) * sizeof(double))

        memset(H, 0, (<size_t>ncv) * (<size_t>ncv) * sizeof(double))
        for c in range(k_keep):
            H[(<size_t>c) * ncv + c] = eig_w[c]
            H[(<size_t>c) * ncv + k_keep] = res_coupl[c]
            H[(<size_t>k_keep) * ncv + c] = res_coupl[c]

        start_j = k_keep

    cdef list result = None
    if converged:
        result = [float(eig_w[c]) for c in range(k)]

    free(Q); free(Q_tmp); free(v); free(H); free(eig_w)
    free(h_proj); free(res_coupl); free(work); free(iwork)
    return result
