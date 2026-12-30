# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
from cpython.list cimport PyList_CheckExact, PyList_GET_SIZE, PyList_GET_ITEM
from cpython.float cimport PyFloat_CheckExact, PyFloat_AS_DOUBLE, PyFloat_AsDouble
from cpython.object cimport PyObject
from libc.stdlib cimport malloc, free, calloc
from libc.string cimport memcpy, memset
from libc.math cimport sqrt
import numpy as np
cimport numpy as cnp
import scipy.linalg
from scipy.linalg.cython_blas cimport dsyrk, dsyr, dgemm
from scipy.linalg.cython_lapack cimport dsyevd

cnp.import_array()

cdef double *_x_buf = NULL
cdef size_t _x_cap = 0


def fast_pca(object X_obj, int n_components):
    global _x_buf, _x_cap
    cdef Py_ssize_t m, d, i, j
    cdef double *X = NULL
    cdef double *means = NULL
    cdef PyObject *row_ptr
    cdef PyObject *val_ptr
    cdef double v, inv_m, neg_m
    cdef size_t need

    if PyList_CheckExact(X_obj):
        m = PyList_GET_SIZE(X_obj)
        if m == 0:
            return np.zeros((n_components, 0), dtype=np.float64)
        row_ptr = PyList_GET_ITEM(X_obj, 0)
        if PyList_CheckExact(<object>row_ptr):
            d = PyList_GET_SIZE(<object>row_ptr)
            need = <size_t>m * <size_t>d
            if need > _x_cap:
                if _x_buf != NULL: free(_x_buf)
                _x_buf = <double *>malloc(need * sizeof(double))
                _x_cap = need
            X = _x_buf
            means = <double *>calloc(<size_t>d, sizeof(double))
            for i in range(m):
                row_ptr = PyList_GET_ITEM(X_obj, i)
                for j in range(d):
                    val_ptr = PyList_GET_ITEM(<object>row_ptr, j)
                    if PyFloat_CheckExact(<object>val_ptr):
                        v = PyFloat_AS_DOUBLE(<object>val_ptr)
                    else:
                        v = PyFloat_AsDouble(<object>val_ptr)
                    X[i * d + j] = v
                    means[j] += v
        else:
            arr_tmp = np.ascontiguousarray(X_obj, dtype=np.float64)
            m, d = arr_tmp.shape[0], arr_tmp.shape[1]
            need = <size_t>m * <size_t>d
            if need > _x_cap:
                if _x_buf != NULL: free(_x_buf)
                _x_buf = <double *>malloc(need * sizeof(double))
                _x_cap = need
            X = _x_buf
            means = <double *>calloc(<size_t>d, sizeof(double))
            memcpy(X, (<cnp.ndarray[double, ndim=2]>arr_tmp).data, need * sizeof(double))
            for i in range(m):
                for j in range(d):
                    means[j] += X[i * d + j]
    else:
        arr_tmp = np.ascontiguousarray(X_obj, dtype=np.float64)
        m, d = arr_tmp.shape[0], arr_tmp.shape[1]
        need = <size_t>m * <size_t>d
        if need > _x_cap:
            if _x_buf != NULL: free(_x_buf)
            _x_buf = <double *>malloc(need * sizeof(double))
            _x_cap = need
        X = _x_buf
        means = <double *>calloc(<size_t>d, sizeof(double))
        memcpy(X, (<cnp.ndarray[double, ndim=2]>arr_tmp).data, need * sizeof(double))
        for i in range(m):
            for j in range(d):
                means[j] += X[i * d + j]

    cdef int mi = <int>m
    cdef int di = <int>d
    cdef int r = n_components
    if r == 0:
        free(means)
        return np.zeros((0, d), dtype=np.float64)

    inv_m = 1.0 / (<double>m)
    for j in range(d):
        means[j] *= inv_m

    cdef char uplo_l = b'L', trans_n = b'N', trans_t = b'T', jobz_v = b'V'
    cdef double one = 1.0, zero = 0.0
    cdef int inc1 = 1, info = 0, lwork = -1, liwork = -1
    cdef double wkopt = 0.0
    cdef int iwkopt = 0

    cdef double *G = NULL
    cdef double *W = NULL
    cdef double *work = NULL
    cdef int *iwork = NULL
    cdef cnp.ndarray[double, ndim=2] V_out = np.empty((r, d), dtype=np.float64)
    cdef double *Vptr = &V_out[0, 0]
    cdef int k, col_idx
    cdef double inv_s

    if mi >= di:
        # Fuse centering into Gram matrix via rank-1 update:
        # G = X^T X - m * mu * mu^T  (saves an entire pass over m x d!)
        G = <double *>malloc(<size_t>di * <size_t>di * sizeof(double))
        W = <double *>malloc(<size_t>di * sizeof(double))
        neg_m = -(<double>m)
        with nogil:
            dsyrk(&uplo_l, &trans_n, &di, &mi, &one, X, &di, &zero, G, &di)
            dsyr(&uplo_l, &di, &neg_m, means, &inc1, G, &di)
            dsyevd(&jobz_v, &uplo_l, &di, G, &di, W, &wkopt, &lwork, &iwkopt, &liwork, &info)
            lwork = <int>wkopt + 1
            liwork = iwkopt + 1
            work = <double *>malloc(<size_t>lwork * sizeof(double))
            iwork = <int *>malloc(<size_t>liwork * sizeof(int))
            dsyevd(&jobz_v, &uplo_l, &di, G, &di, W, work, &lwork, iwork, &liwork, &info)
            free(work)
            free(iwork)
        free(means)

        if info == 0 and W[di - 1] > 0.0 and W[di - r] > 1e-10 * W[di - 1]:
            for k in range(r):
                col_idx = di - 1 - k
                memcpy(Vptr + <size_t>k * <size_t>di, G + <size_t>col_idx * <size_t>di, <size_t>di * sizeof(double))
            free(G)
            free(W)
            return V_out

        free(G)
        free(W)
        X_arr = np.empty((mi, di), dtype=np.float64)
        memcpy((<cnp.ndarray[double, ndim=2]>X_arr).data, X, <size_t>mi * <size_t>di * sizeof(double))
        X_arr -= X_arr.mean(axis=0)
        _, _, Vt = scipy.linalg.svd(X_arr, full_matrices=False, check_finite=False)
        return Vt[:r].copy()
    else:
        for i in range(m):
            for j in range(d):
                X[i * d + j] -= means[j]
        free(means)
        G = <double *>malloc(<size_t>mi * <size_t>mi * sizeof(double))
        W = <double *>malloc(<size_t>mi * sizeof(double))
        with nogil:
            dsyrk(&uplo_l, &trans_t, &mi, &di, &one, X, &di, &zero, G, &mi)
            dsyevd(&jobz_v, &uplo_l, &mi, G, &mi, W, &wkopt, &lwork, &iwkopt, &liwork, &info)
            lwork = <int>wkopt + 1
            liwork = iwkopt + 1
            work = <double *>malloc(<size_t>lwork * sizeof(double))
            iwork = <int *>malloc(<size_t>liwork * sizeof(int))
            dsyevd(&jobz_v, &uplo_l, &mi, G, &mi, W, work, &lwork, iwork, &liwork, &info)
            free(work)
            free(iwork)

        if info == 0 and W[mi - 1] > 0.0 and W[mi - r] > 1e-10 * W[mi - 1]:
            work = <double *>malloc(<size_t>mi * <size_t>r * sizeof(double))
            for k in range(r):
                col_idx = mi - 1 - k
                inv_s = 1.0 / sqrt(W[col_idx])
                for i in range(mi):
                    work[i + k * mi] = G[i + col_idx * mi] * inv_s
            with nogil:
                dgemm(&trans_n, &trans_n, &di, &r, &mi, &one, X, &di, work, &mi, &zero, Vptr, &di)
            free(work)
            free(G)
            free(W)
            return V_out

        free(G)
        free(W)
        X_arr = np.empty((mi, di), dtype=np.float64)
        memcpy((<cnp.ndarray[double, ndim=2]>X_arr).data, X, <size_t>mi * <size_t>di * sizeof(double))
        _, _, Vt = scipy.linalg.svd(X_arr, full_matrices=False, check_finite=False)
        return Vt[:r].copy()
