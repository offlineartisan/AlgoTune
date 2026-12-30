# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
from cpython.list cimport PyList_CheckExact, PyList_GET_SIZE, PyList_GET_ITEM
from cpython.float cimport PyFloat_CheckExact, PyFloat_AS_DOUBLE, PyFloat_AsDouble
from cpython.object cimport PyObject
from libc.stdlib cimport malloc, free
from libc.string cimport memcpy, memset
from libc.math cimport sqrt, fabs
import numpy as np
cimport numpy as cnp
from scipy.linalg.cython_blas cimport dsyrk, dgemv
from scipy.linalg.cython_lapack cimport dpotrf, dpotrs

cnp.import_array()


cdef inline double step_len_vec(const double *x, const double *dx, int n) noexcept nogil:
    cdef double alpha = 1.0, ratio
    cdef int i
    for i in range(n):
        if dx[i] < 0.0:
            ratio = -x[i] / dx[i]
            if ratio < alpha:
                alpha = ratio
    return alpha


def solve_qr_ipm(object X_obj, object y_obj, double tau, bint fit_intercept):
    """
    Frisch-Newton / Mehrotra Predictor-Corrector Interior-Point Method
    for dense Quantile Regression:
      min sum_i (tau * u_i + (1 - tau) * v_i)  s.t. X_tilde @ beta + u - v = y, u, v >= 0
    Returns (coef_list, intercept_list, pred_list) or None if fallback needed.
    """
    cdef Py_ssize_t n_sz, p_sz, i, j
    cdef PyObject *row_ptr
    cdef PyObject *val_ptr
    cdef double val

    # Extract X and y into contiguous buffers
    # Store Xt in C-order (n x d) == Fortran-order (d x n) so columns of Fortran Xt are rows of X_tilde!
    if PyList_CheckExact(X_obj):
        n_sz = PyList_GET_SIZE(X_obj)
        p_sz = PyList_GET_SIZE(<object>PyList_GET_ITEM(X_obj, 0)) if n_sz > 0 else 0
    else:
        X_arr = np.ascontiguousarray(X_obj, dtype=np.float64)
        n_sz, p_sz = X_arr.shape[0], X_arr.shape[1]

    cdef int n = <int>n_sz
    cdef int p = <int>p_sz
    cdef int d = p + (1 if fit_intercept else 0)
    cdef int off = 1 if fit_intercept else 0

    cdef double *Xt = <double *>malloc(<size_t>n * <size_t>d * sizeof(double))
    cdef double *y = <double *>malloc(<size_t>n * sizeof(double))

    if PyList_CheckExact(X_obj):
        for i in range(n):
            row_ptr = PyList_GET_ITEM(X_obj, i)
            if fit_intercept:
                Xt[i * d] = 1.0
            for j in range(p):
                val_ptr = PyList_GET_ITEM(<object>row_ptr, j)
                if PyFloat_CheckExact(<object>val_ptr):
                    val = PyFloat_AS_DOUBLE(<object>val_ptr)
                else:
                    val = PyFloat_AsDouble(<object>val_ptr)
                Xt[i * d + off + j] = val
    else:
        X_arr2 = np.ascontiguousarray(X_obj, dtype=np.float64)
        for i in range(n):
            if fit_intercept:
                Xt[i * d] = 1.0
            memcpy(Xt + i * d + off, (<double *>(<cnp.ndarray[double, ndim=2]>X_arr2).data) + i * p, <size_t>p * sizeof(double))

    if PyList_CheckExact(y_obj):
        for i in range(n):
            val_ptr = PyList_GET_ITEM(y_obj, i)
            if PyFloat_CheckExact(<object>val_ptr):
                y[i] = PyFloat_AS_DOUBLE(<object>val_ptr)
            else:
                y[i] = PyFloat_AsDouble(<object>val_ptr)
    else:
        y_arr = np.ascontiguousarray(y_obj, dtype=np.float64)
        memcpy(y, (<cnp.ndarray[double, ndim=1]>y_arr).data, <size_t>n * sizeof(double))

    # Allocate IPM workspace
    cdef double *beta = <double *>malloc(<size_t>d * sizeof(double))
    cdef double *u = <double *>malloc(<size_t>n * sizeof(double))
    cdef double *v = <double *>malloc(<size_t>n * sizeof(double))
    cdef double *a = <double *>malloc(<size_t>n * sizeof(double))
    cdef double *s = <double *>malloc(<size_t>n * sizeof(double))
    cdef double *Q = <double *>malloc(<size_t>n * sizeof(double))
    cdef double *Xq = <double *>malloc(<size_t>n * <size_t>d * sizeof(double))
    cdef double *H = <double *>malloc(<size_t>d * <size_t>d * sizeof(double))
    cdef double *rhs = <double *>malloc(<size_t>d * sizeof(double))
    cdef double *rd = <double *>malloc(<size_t>d * sizeof(double))
    cdef double *rp = <double *>malloc(<size_t>n * sizeof(double))
    cdef double *rtilde = <double *>malloc(<size_t>n * sizeof(double))
    cdef double *target_d = <double *>malloc(<size_t>d * sizeof(double))
    cdef double *Xbeta = <double *>malloc(<size_t>n * sizeof(double))
    cdef double *Xdb = <double *>malloc(<size_t>n * sizeof(double))
    cdef double *db_aff = <double *>malloc(<size_t>d * sizeof(double))
    cdef double *du_aff = <double *>malloc(<size_t>n * sizeof(double))
    cdef double *dv_aff = <double *>malloc(<size_t>n * sizeof(double))
    cdef double *da_aff = <double *>malloc(<size_t>n * sizeof(double))
    cdef double *ds_aff = <double *>malloc(<size_t>n * sizeof(double))
    cdef double *db = <double *>malloc(<size_t>d * sizeof(double))
    cdef double *du = <double *>malloc(<size_t>n * sizeof(double))
    cdef double *dv = <double *>malloc(<size_t>n * sizeof(double))
    cdef double *da = <double *>malloc(<size_t>n * sizeof(double))
    cdef double *ds = <double *>malloc(<size_t>n * sizeof(double))

    cdef char uplo_l = b'L', trans_n = b'N', trans_t = b'T'
    cdef double one = 1.0, zero = 0.0, neg_one = -1.0
    cdef int inc1 = 1, info = 0, nrhs = 1
    cdef int it
    cdef double sq_q, mu, mu_aff, sigma, ap, ad, a_p, a_d, gap, pinf, dinf, res_i
    cdef double one_m_tau = 1.0 - tau
    cdef bint ok = True

    with nogil:
        # target_d = (1 - tau) * Xt_F @ 1  (note: Xt is Fortran (d x n))
        for j in range(d):
            target_d[j] = 0.0
        for i in range(n):
            for j in range(d):
                target_d[j] += Xt[i * d + j]
        for j in range(d):
            target_d[j] *= one_m_tau

        # Warm-start beta with OLS: (X^T X) beta = X^T y
        dsyrk(&uplo_l, &trans_n, &d, &n, &one, Xt, &d, &zero, H, &d)
        for j in range(d):
            H[j * d + j] += 1e-10
        dgemv(&trans_n, &d, &n, &one, Xt, &d, y, &inc1, &zero, beta, &inc1)
        dpotrf(&uplo_l, &d, H, &d, &info)
        if info == 0:
            dpotrs(&uplo_l, &d, &nrhs, H, &d, beta, &d, &info)
        else:
            memset(beta, 0, <size_t>d * sizeof(double))

        # Xbeta = X @ beta = Xt_F^T @ beta
        dgemv(&trans_t, &d, &n, &one, Xt, &d, beta, &inc1, &zero, Xbeta, &inc1)

        # Initialize interior point strictly feasible wrt a + s = 1, u,v,a,s > 0
        for i in range(n):
            res_i = y[i] - Xbeta[i]
            if res_i >= 0.0:
                u[i] = res_i + 0.5
                v[i] = 0.5
            else:
                u[i] = 0.5
                v[i] = -res_i + 0.5
            a[i] = one_m_tau
            s[i] = tau
            if a[i] < 0.05:
                a[i] = 0.05; s[i] = 0.95
            elif s[i] < 0.05:
                s[i] = 0.05; a[i] = 0.95

        for it in range(60):
            # Compute residuals:
            # rp = y - Xbeta - u + v
            # rd = target_d - Xt_F @ a
            pinf = 0.0
            gap = 0.0
            for i in range(n):
                rp[i] = y[i] - Xbeta[i] - u[i] + v[i]
                if fabs(rp[i]) > pinf:
                    pinf = fabs(rp[i])
                gap += u[i] * s[i] + v[i] * a[i]

            dgemv(&trans_n, &d, &n, &neg_one, Xt, &d, a, &inc1, &zero, rd, &inc1)
            dinf = 0.0
            for j in range(d):
                rd[j] += target_d[j]
                if fabs(rd[j]) > dinf:
                    dinf = fabs(rd[j])

            mu = gap / (2.0 * <double>n)
            if gap < 1e-10 and pinf < 1e-9 and dinf < 1e-9:
                break

            # Form Q_i = 1 / (u_i/s_i + v_i/a_i), Xq = sqrt(Q) * X, H = X^T Q X
            for i in range(n):
                Q[i] = 1.0 / (u[i] / s[i] + v[i] / a[i])
                sq_q = sqrt(Q[i])
                for j in range(d):
                    Xq[i * d + j] = Xt[i * d + j] * sq_q

            dsyrk(&uplo_l, &trans_n, &d, &n, &one, Xq, &d, &zero, H, &d)
            for j in range(d):
                H[j * d + j] += 1e-13
            dpotrf(&uplo_l, &d, H, &d, &info)
            if info != 0:
                ok = False
                break

            # --- 1) Affine-scaling predictor step ---
            # r_us = -u * s, r_va = -v * a
            # rtilde = rp - r_us/s + r_va/a = rp + u - v = y - Xbeta
            for i in range(n):
                rtilde[i] = Q[i] * (rp[i] + u[i] - v[i])
            dgemv(&trans_n, &d, &n, &one, Xt, &d, rtilde, &inc1, &zero, db_aff, &inc1)
            for j in range(d):
                db_aff[j] -= rd[j]
            dpotrs(&uplo_l, &d, &nrhs, H, &d, db_aff, &d, &info)
            if info != 0:
                ok = False
                break

            dgemv(&trans_t, &d, &n, &one, Xt, &d, db_aff, &inc1, &zero, Xdb, &inc1)
            for i in range(n):
                da_aff[i] = Q[i] * ((rp[i] + u[i] - v[i]) - Xdb[i])
                ds_aff[i] = -da_aff[i]
                du_aff[i] = (-u[i] * s[i] + u[i] * da_aff[i]) / s[i]
                dv_aff[i] = (-v[i] * a[i] - v[i] * da_aff[i]) / a[i]

            # Max affine step lengths
            ap = step_len_vec(u, du_aff, n)
            a_p = step_len_vec(v, dv_aff, n)
            if a_p < ap: ap = a_p
            ad = step_len_vec(a, da_aff, n)
            a_d = step_len_vec(s, ds_aff, n)
            if a_d < ad: ad = a_d

            mu_aff = 0.0
            for i in range(n):
                mu_aff += (u[i] + ap * du_aff[i]) * (s[i] + ad * ds_aff[i]) + \
                          (v[i] + ap * dv_aff[i]) * (a[i] + ad * da_aff[i])
            mu_aff /= (2.0 * <double>n)
            sigma = (mu_aff / mu)
            sigma = sigma * sigma * sigma
            if sigma > 0.5:
                sigma = 0.5

            # --- 2) Mehrotra corrector + centering step (reusing Cholesky factor H!) ---
            # r_us = sigma*mu - u*s - du_aff*ds_aff
            # r_va = sigma*mu - v*a - dv_aff*da_aff
            # rtilde_i = rp_i - r_us/s_i + r_va/a_i
            for i in range(n):
                rtilde[i] = Q[i] * (
                    rp[i]
                    - (sigma * mu - u[i] * s[i] - du_aff[i] * ds_aff[i]) / s[i]
                    + (sigma * mu - v[i] * a[i] - dv_aff[i] * da_aff[i]) / a[i]
                )
            dgemv(&trans_n, &d, &n, &one, Xt, &d, rtilde, &inc1, &zero, db, &inc1)
            for j in range(d):
                db[j] -= rd[j]
            dpotrs(&uplo_l, &d, &nrhs, H, &d, db, &d, &info)
            if info != 0:
                ok = False
                break

            dgemv(&trans_t, &d, &n, &one, Xt, &d, db, &inc1, &zero, Xdb, &inc1)
            for i in range(n):
                da[i] = rtilde[i] - Q[i] * Xdb[i]
                ds[i] = -da[i]
                du[i] = (sigma * mu - u[i] * s[i] - du_aff[i] * ds_aff[i] + u[i] * da[i]) / s[i]
                dv[i] = (sigma * mu - v[i] * a[i] - dv_aff[i] * da_aff[i] - v[i] * da[i]) / a[i]

            ap = step_len_vec(u, du, n)
            a_p = step_len_vec(v, dv, n)
            if a_p < ap: ap = a_p
            ap = 0.9995 * ap
            if ap > 1.0: ap = 1.0

            ad = step_len_vec(a, da, n)
            a_d = step_len_vec(s, ds, n)
            if a_d < ad: ad = a_d
            ad = 0.9995 * ad
            if ad > 1.0: ad = 1.0

            for j in range(d):
                beta[j] += ap * db[j]
            for i in range(n):
                Xbeta[i] += ap * Xdb[i]
                u[i] += ap * du[i]
                v[i] += ap * dv[i]
                a[i] += ad * da[i]
                s[i] += ad * ds[i]

        if gap > 1e-6 or pinf > 1e-6 or dinf > 1e-6:
            ok = False

    cdef list coef_list = None
    cdef list int_list = None
    cdef list pred_list = None
    if ok:
        if fit_intercept:
            int_list = [beta[0]]
            coef_list = [beta[1 + j] for j in range(p)]
        else:
            int_list = [0.0]
            coef_list = [beta[j] for j in range(p)]
        pred_list = [Xbeta[i] for i in range(n)]

    free(Xt); free(y); free(beta); free(u); free(v); free(a); free(s)
    free(Q); free(Xq); free(H); free(rhs); free(rd); free(rp); free(rtilde)
    free(target_d); free(Xbeta); free(Xdb)
    free(db_aff); free(du_aff); free(dv_aff); free(da_aff); free(ds_aff)
    free(db); free(du); free(dv); free(da); free(ds)

    if not ok:
        return None
    return {"coef": coef_list, "intercept": int_list, "predictions": pred_list}
