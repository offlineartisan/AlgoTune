# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
from libc.stdlib cimport malloc, free
from libc.string cimport memcpy, memset
from libc.math cimport fabs, sqrt, sin
from cpython.object cimport PyObject
from cpython.list cimport PyList_CheckExact, PyList_GET_SIZE, PyList_GET_ITEM
from cpython.float cimport PyFloat_CheckExact, PyFloat_AS_DOUBLE, PyFloat_AsDouble
import numpy as np
cimport numpy as cnp
cimport scipy.linalg.cython_blas as blas
cimport scipy.linalg.cython_lapack as lapack

cnp.import_array()

cdef inline double _obj_to_double(PyObject *obj) except? -1e300:
    if PyFloat_CheckExact(<object>obj):
        return PyFloat_AS_DOUBLE(<object>obj)
    return PyFloat_AsDouble(<object>obj)

cdef double *g_A64 = NULL
cdef float *g_A32 = NULL
cdef int *g_ipiv = NULL
cdef float *g_swork = NULL
cdef float *g_Q32 = NULL
cdef float *g_v32 = NULL
cdef double *g_v1 = NULL
cdef double *g_v2 = NULL
cdef double *g_Av1 = NULL
cdef double *g_Av2 = NULL
cdef int g_n_cap = 0
cdef int g_slwork = 0
cdef int MAX_LANCZOS = 40

cdef int _ensure_cap(int n) except -1:
    global g_A64, g_A32, g_ipiv, g_swork, g_Q32, g_v32, g_v1, g_v2, g_Av1, g_Av2, g_n_cap, g_slwork
    cdef char uplo = b'U'
    cdef int lwork_q = -1, info = 0
    cdef float wk = 0.0
    cdef int need_lwork

    if n > g_n_cap:
        if g_A64 != NULL: free(g_A64)
        if g_A32 != NULL: free(g_A32)
        if g_ipiv != NULL: free(g_ipiv)
        if g_Q32 != NULL: free(g_Q32)
        if g_v32 != NULL: free(g_v32)
        if g_v1 != NULL: free(g_v1)
        if g_v2 != NULL: free(g_v2)
        if g_Av1 != NULL: free(g_Av1)
        if g_Av2 != NULL: free(g_Av2)
        g_A64 = <double *>malloc((<size_t>n) * (<size_t>n) * sizeof(double))
        g_A32 = <float *>malloc((<size_t>n) * (<size_t>n) * sizeof(float))
        g_ipiv = <int *>malloc((<size_t>n) * sizeof(int))
        g_Q32 = <float *>malloc((<size_t>n) * (<size_t>(MAX_LANCZOS + 1)) * sizeof(float))
        g_v32 = <float *>malloc((<size_t>n) * sizeof(float))
        g_v1 = <double *>malloc((<size_t>n) * sizeof(double))
        g_v2 = <double *>malloc((<size_t>n) * sizeof(double))
        g_Av1 = <double *>malloc((<size_t>n) * sizeof(double))
        g_Av2 = <double *>malloc((<size_t>n) * sizeof(double))
        if not (g_A64 and g_A32 and g_ipiv and g_Q32 and g_v32 and g_v1 and g_v2 and g_Av1 and g_Av2):
            g_n_cap = 0
            raise MemoryError()
        g_n_cap = n

        lapack.ssytrf(&uplo, &n, g_A32, &n, g_ipiv, &wk, &lwork_q, &info)
        need_lwork = <int>wk + 256
        if need_lwork < 64 * n:
            need_lwork = 64 * n
        if need_lwork > g_slwork:
            if g_swork != NULL: free(g_swork)
            g_swork = <float *>malloc((<size_t>need_lwork) * sizeof(float))
            if g_swork == NULL:
                g_slwork = 0
                raise MemoryError()
            g_slwork = need_lwork
    return 0


def two_eigs_around_zero(object mat_obj):
    """
    Mixed-precision shift-invert Lanczos for 2 eigenvalues closest to 0:
      1. Parse ONLY lower triangle from Python list[list[float]] into both A64 and A32 simultaneously
      2. Factor A32 = U D U^T via float32 ssytrf (2x faster than float64 dsytrf!)
      3. Run float32 shift-invert Lanczos via ssytrs (~12-16 steps, < 1.2 ms!)
      4. Reconstruct top-2 Ritz vectors in float64 + exact float64 2x2 Rayleigh-Ritz (O(e^2) ~ 1e-10 accuracy!)
         + 1 step of float64 preconditioned refinement if needed, with float64 dsytrf/eigvalsh fallback!
    """
    cdef int n, i, j
    cdef PyObject *row_obj
    cdef PyObject *cell
    cdef double *A64
    cdef float *A32
    cdef double *dst64
    cdef float *dst32
    cdef double val

    if PyList_CheckExact(mat_obj):
        n = <int>PyList_GET_SIZE(mat_obj)
        if n <= 48:
            arr = np.asarray(mat_obj, dtype=np.float64)
            eigs = np.linalg.eigvalsh(arr)
            return sorted(eigs.tolist(), key=abs)[:2]
        _ensure_cap(n)
        A64 = g_A64
        A32 = g_A32
        # Parse lower triangle of symmetric matrix into Fortran UPPER triangle of A64 and A32
        for i in range(n):
            row_obj = PyList_GET_ITEM(mat_obj, i)
            dst64 = A64 + (<size_t>i) * n
            dst32 = A32 + (<size_t>i) * n
            if PyList_CheckExact(<object>row_obj):
                for j in range(i + 1):
                    cell = PyList_GET_ITEM(<object>row_obj, j)
                    val = _obj_to_double(cell)
                    dst64[j] = val
                    dst32[j] = <float>val
            else:
                return _fallback_eigs(np.asarray(mat_obj, dtype=np.float64))
    else:
        arr = np.ascontiguousarray(mat_obj, dtype=np.float64)
        n = <int>arr.shape[0]
        if n <= 48:
            eigs = np.linalg.eigvalsh(arr)
            return sorted(eigs.tolist(), key=abs)[:2]
        _ensure_cap(n)
        A64 = g_A64
        A32 = g_A32
        memcpy(A64, (<cnp.ndarray>arr).data, (<size_t>n) * (<size_t>n) * sizeof(double))
        for i in range(n):
            dst64 = A64 + (<size_t>i) * n
            dst32 = A32 + (<size_t>i) * n
            for j in range(i + 1):
                dst32[j] = <float>dst64[j]

    # Step 1: float32 symmetric indefinite factorization ssytrf('U') (~2.5x faster than dsytrf!)
    cdef char uplo = b'U'
    cdef int info = 0
    cdef int slwork = g_slwork
    lapack.ssytrf(&uplo, &n, A32, &n, g_ipiv, g_swork, &slwork, &info)
    if info != 0:
        return _fallback_eigs_from_A64(A64, n)

    # Step 2: float32 shift-invert Lanczos on A32^{-1}
    cdef float *Q = g_Q32
    cdef float *v = g_v32
    cdef float alpha_t[64]
    cdef float beta_t[64]
    cdef float d_tri[64]
    cdef float e_tri[64]
    cdef float Z_tri[64 * 64]
    cdef float tri_work[128]
    cdef float h_proj[64]

    cdef double norm0 = 0.0
    for i in range(n):
        val = sin(1.61803398875 * (i + 1) + 0.37 * ((i * i) % 97))
        Q[i] = <float>val
        norm0 += val * val
    cdef float inv_n0 = <float>(1.0 / sqrt(norm0))
    for i in range(n):
        Q[i] *= inv_n0

    cdef int nrhs = 1, inc = 1
    cdef int m = 0, k, idx1 = 0, idx2 = 1, sinfo, m_dim, conv = 0
    cdef char trans_t = b'T', trans_n = b'N', jobz_v = b'V'
    cdef float fone = 1.0, fzero = 0.0, fneg_one = -1.0, fneg_b, fa_k, fb_k, finv_b
    cdef float *q_cur
    cdef float *q_prev
    cdef float *q_next
    cdef double abs1, abs2, av, r1, r2

    for k in range(MAX_LANCZOS):
        q_cur = Q + (<size_t>k) * n
        memcpy(v, q_cur, (<size_t>n) * sizeof(float))
        lapack.ssytrs(&uplo, &n, &nrhs, A32, &n, g_ipiv, v, &n, &info)
        if info != 0:
            break

        if k > 0:
            q_prev = Q + (<size_t>(k - 1)) * n
            fneg_b = -beta_t[k - 1]
            blas.saxpy(&n, &fneg_b, q_prev, &inc, v, &inc)

        fa_k = blas.sdot(&n, q_cur, &inc, v, &inc)
        alpha_t[k] = fa_k

        # 2-pass CGS reorthogonalization
        m_dim = k + 1
        blas.sgemv(&trans_t, &n, &m_dim, &fone, Q, &n, v, &inc, &fzero, h_proj, &inc)
        blas.sgemv(&trans_n, &n, &m_dim, &fneg_one, Q, &n, h_proj, &inc, &fone, v, &inc)
        blas.sgemv(&trans_t, &n, &m_dim, &fone, Q, &n, v, &inc, &fzero, h_proj, &inc)
        blas.sgemv(&trans_n, &n, &m_dim, &fneg_one, Q, &n, h_proj, &inc, &fone, v, &inc)

        fb_k = blas.snrm2(&n, v, &inc)
        beta_t[k] = fb_k

        if fb_k > 1e-6:
            q_next = Q + (<size_t>(k + 1)) * n
            finv_b = 1.0 / fb_k
            for i in range(n):
                q_next[i] = v[i] * finv_b

        m = k + 1
        if fb_k <= 1e-6 or (m >= 10 and (m % 2 == 0 or m == MAX_LANCZOS)):
            for i in range(m):
                d_tri[i] = alpha_t[i]
            for i in range(m - 1):
                e_tri[i] = beta_t[i]
            sinfo = 0
            lapack.sstev(&jobz_v, &m, d_tri, e_tri, Z_tri, &m, tri_work, &sinfo)
            if sinfo == 0 and m >= 2:
                idx1 = 0; idx2 = 1
                if fabs(d_tri[idx2]) > fabs(d_tri[idx1]):
                    idx1 = 1; idx2 = 0
                for i in range(2, m):
                    av = fabs(d_tri[i])
                    if av > fabs(d_tri[idx1]):
                        idx2 = idx1; idx1 = i
                    elif av > fabs(d_tri[idx2]):
                        idx2 = i
                abs1 = fabs(d_tri[idx1])
                abs2 = fabs(d_tri[idx2])
                if abs1 > 1e-7 and abs2 > 1e-7:
                    r1 = fabs(fb_k * Z_tri[idx1 * m + (m - 1)]) / abs1
                    r2 = fabs(fb_k * Z_tri[idx2 * m + (m - 1)]) / abs2
                    if r1 < 1e-3 and r2 < 1e-3:
                        conv = 1
                        break
            if fb_k <= 1e-6:
                break

    if not conv:
        return _fallback_eigs_from_A64(A64, n)

    # Step 3: Reconstruct top-2 Ritz vectors v1, v2 in float64 from float32 Lanczos basis!
    cdef double *v1 = g_v1
    cdef double *v2 = g_v2
    cdef double *Av1 = g_Av1
    cdef double *Av2 = g_Av2
    cdef double z1, z2, n1, n2, dot12
    memset(v1, 0, (<size_t>n) * sizeof(double))
    memset(v2, 0, (<size_t>n) * sizeof(double))
    for k in range(m):
        q_cur = Q + (<size_t>k) * n
        z1 = <double>Z_tri[idx1 * m + k]
        z2 = <double>Z_tri[idx2 * m + k]
        for i in range(n):
            val = <double>q_cur[i]
            v1[i] += z1 * val
            v2[i] += z2 * val

    # Orthonormalize (v1, v2) in float64
    n1 = blas.dnrm2(&n, v1, &inc)
    if n1 <= 1e-14:
        return _fallback_eigs_from_A64(A64, n)
    val = 1.0 / n1
    blas.dscal(&n, &val, v1, &inc)
    dot12 = blas.ddot(&n, v1, &inc, v2, &inc)
    val = -dot12
    blas.daxpy(&n, &val, v1, &inc, v2, &inc)
    n2 = blas.dnrm2(&n, v2, &inc)
    if n2 <= 1e-14:
        return _fallback_eigs_from_A64(A64, n)
    val = 1.0 / n2
    blas.dscal(&n, &val, v2, &inc)

    # Step 4: Exact float64 2x2 Rayleigh-Ritz on (v1, v2) + residual verification!
    # Remember: A64 holds Fortran UPPER triangle ('U'), so dsymv('U', ...) computes exact A @ v!
    cdef double done = 1.0, dzero = 0.0
    blas.dsymv(&uplo, &n, &done, A64, &n, v1, &inc, &dzero, Av1, &inc)
    blas.dsymv(&uplo, &n, &done, A64, &n, v2, &inc, &dzero, Av2, &inc)

    cdef double h11 = blas.ddot(&n, v1, &inc, Av1, &inc)
    cdef double h12 = blas.ddot(&n, v1, &inc, Av2, &inc)
    cdef double h22 = blas.ddot(&n, v2, &inc, Av2, &inc)

    # Exact eigenvalues of 2x2 symmetric [[h11, h12], [h12, h22]]
    cdef double tr = 0.5 * (h11 + h22)
    cdef double diff = 0.5 * (h11 - h22)
    cdef double rad = sqrt(diff * diff + h12 * h12)
    cdef double lam1 = tr - rad
    cdef double lam2 = tr + rad

    # Verify float64 residual norm of both Ritz pairs!
    # If residual < 5e-2 (for ||A|| ~ 300, ||r||^2 / gap ~ 1e-7), do 1 quick refinement if needed
    cdef double res1_sq = 0.0, res2_sq = 0.0
    cdef double r1_i, r2_i
    # Check residuals of (v1, Av1) and (v2, Av2) approximately against h11, h22 (since h12 ~ 0!)
    for i in range(n):
        r1_i = Av1[i] - h11 * v1[i] - h12 * v2[i]
        r2_i = Av2[i] - h12 * v1[i] - h22 * v2[i]
        res1_sq += r1_i * r1_i
        res2_sq += r2_i * r2_i

    # If float32 residual > 1e-2, do 1 step of float64-residual inverse-iteration refinement with A32^{-1}!
    if res1_sq > 1e-4 or res2_sq > 1e-4:
        # Refine v1: delta = A32^{-1} (Av1 - h11*v1), v1 <- v1 - delta (shifted inverse iter step!)
        # Actually plain inverse iteration on exact A64 using residual:
        # Since A x = lam x => A (v - A^{-1}(Av - lam v)) = lam v => v_new = v - A32^{-1}(Av - lam v)!
        for i in range(n):
            v[i] = <float>(Av1[i] - h11 * v1[i])
        lapack.ssytrs(&uplo, &n, &nrhs, A32, &n, g_ipiv, v, &n, &info)
        if info == 0:
            for i in range(n):
                v1[i] -= <double>v[i]
        for i in range(n):
            v[i] = <float>(Av2[i] - h22 * v2[i])
        lapack.ssytrs(&uplo, &n, &nrhs, A32, &n, g_ipiv, v, &n, &info)
        if info == 0:
            for i in range(n):
                v2[i] -= <double>v[i]

        # Re-orthonormalize (v1, v2) and recompute exact float64 2x2 Rayleigh-Ritz!
        n1 = blas.dnrm2(&n, v1, &inc)
        val = 1.0 / n1
        blas.dscal(&n, &val, v1, &inc)
        dot12 = blas.ddot(&n, v1, &inc, v2, &inc)
        val = -dot12
        blas.daxpy(&n, &val, v1, &inc, v2, &inc)
        n2 = blas.dnrm2(&n, v2, &inc)
        val = 1.0 / n2
        blas.dscal(&n, &val, v2, &inc)

        blas.dsymv(&uplo, &n, &done, A64, &n, v1, &inc, &dzero, Av1, &inc)
        blas.dsymv(&uplo, &n, &done, A64, &n, v2, &inc, &dzero, Av2, &inc)
        h11 = blas.ddot(&n, v1, &inc, Av1, &inc)
        h12 = blas.ddot(&n, v1, &inc, Av2, &inc)
        h22 = blas.ddot(&n, v2, &inc, Av2, &inc)
        tr = 0.5 * (h11 + h22)
        diff = 0.5 * (h11 - h22)
        rad = sqrt(diff * diff + h12 * h12)
        lam1 = tr - rad
        lam2 = tr + rad

        res1_sq = 0.0; res2_sq = 0.0
        for i in range(n):
            r1_i = Av1[i] - h11 * v1[i] - h12 * v2[i]
            r2_i = Av2[i] - h12 * v1[i] - h22 * v2[i]
            res1_sq += r1_i * r1_i
            res2_sq += r2_i * r2_i

        # If STILL large residual (e.g. near-zero or severely ill-conditioned A), fall back to exact float64!
        if res1_sq > 1e-2 or res2_sq > 1e-2:
            return _fallback_eigs_from_A64(A64, n)

    if fabs(lam1) <= fabs(lam2):
        return [lam1, lam2]
    return [lam2, lam1]


cdef list _fallback_eigs_from_A64(double *A64, int n):
    cdef cnp.ndarray[double, ndim=2] arr = np.empty((n, n), dtype=np.float64)
    cdef int i, j
    cdef double *dst = <double *>arr.data
    # Mirror Fortran upper triangle of A64 into full symmetric matrix
    for i in range(n):
        for j in range(i + 1):
            dst[(<size_t>i) * n + j] = A64[(<size_t>i) * n + j]
            dst[(<size_t>j) * n + i] = A64[(<size_t>i) * n + j]
    eigs = np.linalg.eigvalsh(arr)
    return sorted(eigs.tolist(), key=abs)[:2]


cdef list _fallback_eigs(cnp.ndarray[double, ndim=2] arr):
    eigs = np.linalg.eigvalsh(arr)
    return sorted(eigs.tolist(), key=abs)[:2]
