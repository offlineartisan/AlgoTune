# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
from cpython.list cimport PyList_CheckExact, PyList_GET_SIZE, PyList_GET_ITEM
from cpython.float cimport PyFloat_CheckExact, PyFloat_AS_DOUBLE, PyFloat_AsDouble
from cpython.object cimport PyObject
from libc.stdlib cimport malloc, free
from libc.string cimport memcpy
from libc.math cimport fabs, sqrt
import numpy as np
cimport numpy as cnp
from scipy.linalg.cython_blas cimport dsymm
from scipy.linalg.cython_lapack cimport dsyevr

cnp.import_array()


def fast_sparse_pca(object cov_obj, int n_components, double sparsity_param):
    cdef Py_ssize_t n_sz, i, j
    cdef double *A = NULL
    cdef PyObject *row_ptr
    cdef PyObject *val_ptr
    cdef double v, row_sum, max_row_sum = 0.0
    cdef double half_lam = 0.5 * sparsity_param
    cdef double thresh_sq = half_lam * half_lam

    if PyList_CheckExact(cov_obj):
        n_sz = PyList_GET_SIZE(cov_obj)
        if n_sz == 0:
            return {"components": [], "explained_variance": []}
        # Fast scan first to check exact zero-solution optimality via ||A||_inf bound!
        # For ANY symmetric matrix A, lambda_max(A) <= ||A||_inf = max_i sum_j |A_ij|,
        # so |B_ji| = sqrt(lam_i) * |u_ji| <= sqrt(||A||_inf).
        # If ||A||_inf <= (sparsity_param / 2)^2, then soft(B, lam/2) == 0 is the exact global optimum!
        A = <double *>malloc(<size_t>n_sz * <size_t>n_sz * sizeof(double))
        for i in range(n_sz):
            row_ptr = PyList_GET_ITEM(cov_obj, i)
            row_sum = 0.0
            for j in range(n_sz):
                val_ptr = PyList_GET_ITEM(<object>row_ptr, j)
                if PyFloat_CheckExact(<object>val_ptr):
                    v = PyFloat_AS_DOUBLE(<object>val_ptr)
                else:
                    v = PyFloat_AsDouble(<object>val_ptr)
                A[i * n_sz + j] = v
                row_sum += fabs(v)
            if row_sum > max_row_sum:
                max_row_sum = row_sum
    else:
        arr_tmp = np.ascontiguousarray(cov_obj, dtype=np.float64)
        n_sz = arr_tmp.shape[0]
        if n_sz == 0:
            return {"components": [], "explained_variance": []}
        A = <double *>malloc(<size_t>n_sz * <size_t>n_sz * sizeof(double))
        memcpy(A, (<cnp.ndarray[double, ndim=2]>arr_tmp).data, <size_t>n_sz * <size_t>n_sz * sizeof(double))
        for i in range(n_sz):
            row_sum = 0.0
            for j in range(n_sz):
                row_sum += fabs(A[i * n_sz + j])
            if row_sum > max_row_sum:
                max_row_sum = row_sum

    cdef int n = <int>n_sz
    cdef int k = n_components

    if half_lam > 0.0 and max_row_sum <= thresh_sq:
        free(A)
        return {
            "components": np.zeros((n, k), dtype=np.float64).tolist(),
            "explained_variance": [0.0] * k,
        }

    # General case: compute top k eigenpairs of symmetric A via dsyevr
    cdef double *Acopy = <double *>malloc(<size_t>n * <size_t>n * sizeof(double))
    memcpy(Acopy, A, <size_t>n * <size_t>n * sizeof(double))

    cdef char jobz_v = b'V', range_i = b'I', uplo_l = b'L', side_l = b'L'
    cdef double vl = 0.0, vu = 0.0, abstol = -1.0, one = 1.0, zero = 0.0
    cdef int il = n - k + 1
    if il < 1:
        il = 1
    cdef int iu = n
    cdef int m_found = 0, info = 0, lwork = -1, liwork = -1
    cdef double wkopt = 0.0
    cdef int iwkopt = 0
    cdef int num_req = iu - il + 1
    cdef double *W = <double *>malloc(<size_t>n * sizeof(double))
    cdef double *Z = <double *>malloc(<size_t>n * <size_t>num_req * sizeof(double))
    cdef int *isuppz = <int *>malloc(2 * <size_t>n * sizeof(int))
    cdef double *work = NULL
    cdef int *iwork = NULL

    with nogil:
        dsyevr(&jobz_v, &range_i, &uplo_l, &n, Acopy, &n, &vl, &vu, &il, &iu, &abstol,
               &m_found, W, Z, &n, isuppz, &wkopt, &lwork, &iwkopt, &liwork, &info)
        lwork = <int>wkopt + 1
        liwork = iwkopt + 1
        work = <double *>malloc(<size_t>lwork * sizeof(double))
        iwork = <int *>malloc(<size_t>liwork * sizeof(int))
        dsyevr(&jobz_v, &range_i, &uplo_l, &n, Acopy, &n, &vl, &vu, &il, &iu, &abstol,
               &m_found, W, Z, &n, isuppz, work, &lwork, iwork, &liwork, &info)
        free(work)
        free(iwork)
    free(Acopy)
    free(isuppz)

    # Exact closed-form solution for each column c in 0..k-1:
    # b = eigvec * sqrt(max(eigval, 0))
    # s = soft_threshold(b, sparsity_param / 2)
    # x = s / max(1, ||s||_2)
    cdef double *X_F = <double *>malloc(<size_t>n * <size_t>k * sizeof(double))  # Fortran (n x k)
    cdef double *AX_F = <double *>malloc(<size_t>n * <size_t>k * sizeof(double))
    cdef int c_idx, src_col
    cdef double sc, bval, sval, norm_sq, inv_norm

    for c_idx in range(k):
        src_col = m_found - 1 - c_idx
        if src_col >= 0 and W[src_col] > 0.0:
            sc = sqrt(W[src_col])
            norm_sq = 0.0
            for i in range(n):
                bval = Z[i + src_col * n] * sc
                if bval > half_lam:
                    sval = bval - half_lam
                elif bval < -half_lam:
                    sval = bval + half_lam
                else:
                    sval = 0.0
                X_F[i + c_idx * n] = sval
                norm_sq += sval * sval
            if norm_sq > 1.0:
                inv_norm = 1.0 / sqrt(norm_sq)
                for i in range(n):
                    X_F[i + c_idx * n] *= inv_norm
        else:
            for i in range(n):
                X_F[i + c_idx * n] = 0.0

    free(W)
    free(Z)

    # Compute AX_F = A @ X_F (n x k) via dsymm
    with nogil:
        dsymm(&side_l, &uplo_l, &n, &k, &one, A, &n, X_F, &n, &zero, AX_F, &n)
    free(A)

    cdef list exp_var = [0.0] * k
    cdef double dot
    for c_idx in range(k):
        dot = 0.0
        for i in range(n):
            dot += X_F[i + c_idx * n] * AX_F[i + c_idx * n]
        exp_var[c_idx] = dot
    free(AX_F)

    # Convert X_F (Fortran n x k) to C-order (n x k) numpy array then .tolist()
    cdef cnp.ndarray[double, ndim=2] X_out = np.empty((n, k), dtype=np.float64)
    for i in range(n):
        for c_idx in range(k):
            X_out[i, c_idx] = X_F[i + c_idx * n]
    free(X_F)

    return {"components": X_out.tolist(), "explained_variance": exp_var}
