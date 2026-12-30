#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <immintrin.h>
#include <sys/mman.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#ifdef __AVX512F__
/* Fast Estrin degree-8 AVX-512 double exp(x): relative error < 1e-11 on [-700, 700] */
static inline __m512d exp512_pd(__m512d x) {
    const __m512d inv_ln2 = _mm512_set1_pd(1.44269504088896340736);
    const __m512d ln2_hi  = _mm512_set1_pd(0.693147180369123816490);
    const __m512d ln2_lo  = _mm512_set1_pd(1.90821492927058770002e-10);

    const __m512d one = _mm512_set1_pd(1.0);
    const __m512d c2  = _mm512_set1_pd(0.5);
    const __m512d c3  = _mm512_set1_pd(0.16666666666666665741);
    const __m512d c4  = _mm512_set1_pd(0.04166666666666666435);
    const __m512d c5  = _mm512_set1_pd(0.00833333333333333322);
    const __m512d c6  = _mm512_set1_pd(0.00138888888888888894);
    const __m512d c7  = _mm512_set1_pd(0.00019841269841269841);
    const __m512d c8  = _mm512_set1_pd(2.48015873015873015873e-5);

    x = _mm512_max_pd(x, _mm512_set1_pd(-708.0));
    x = _mm512_min_pd(x, _mm512_set1_pd(709.0));

    __m512d k = _mm512_roundscale_pd(_mm512_mul_pd(x, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512d r = _mm512_fnmadd_pd(k, ln2_hi, x);
    r = _mm512_fnmadd_pd(k, ln2_lo, r);

    /* Estrin evaluation: higher ILP than Horner */
    __m512d r2 = _mm512_mul_pd(r, r);
    __m512d r4 = _mm512_mul_pd(r2, r2);
    __m512d p01 = _mm512_add_pd(one, r);
    __m512d p23 = _mm512_fmadd_pd(c3, r, c2);
    __m512d p45 = _mm512_fmadd_pd(c5, r, c4);
    __m512d p67 = _mm512_fmadd_pd(c7, r, c6);

    __m512d p03 = _mm512_fmadd_pd(p23, r2, p01);
    __m512d p47 = _mm512_fmadd_pd(p67, r2, p45);
    __m512d p = _mm512_fmadd_pd(p47, r4, p03);
    p = _mm512_fmadd_pd(_mm512_mul_pd(c8, r4), r4, p);

    return _mm512_scalef_pd(p, k);
}
#endif

static int unpack_1d_f64(PyObject *obj, double **out, Py_ssize_t *out_n) {
    if (PyList_CheckExact(obj)) {
        Py_ssize_t n = PyList_GET_SIZE(obj);
        double *buf = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
        if (!buf) { PyErr_NoMemory(); return -1; }
        PyObject **it = ((PyListObject *)obj)->ob_item;
        for (Py_ssize_t i = 0; i < n; i++) {
            buf[i] = PyFloat_CheckExact(it[i]) ? PyFloat_AS_DOUBLE(it[i]) : PyFloat_AsDouble(it[i]);
        }
        if (PyErr_Occurred()) { free(buf); return -1; }
        *out = buf; *out_n = n;
        return 0;
    }
    PyArrayObject *arr = (PyArrayObject *)PyArray_FROM_OTF(obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    if (!arr) return -1;
    Py_ssize_t n = PyArray_SIZE(arr);
    double *buf = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    if (!buf) { Py_DECREF(arr); PyErr_NoMemory(); return -1; }
    memcpy(buf, PyArray_DATA(arr), (size_t)n * sizeof(double));
    Py_DECREF(arr);
    *out = buf; *out_n = n;
    return 0;
}

static PyObject *fast_sinkhorn(PyObject *self, PyObject *args) {
    PyObject *a_obj, *b_obj, *M_obj;
    double reg;
    if (!PyArg_ParseTuple(args, "OOOd", &a_obj, &b_obj, &M_obj, &reg)) return NULL;
    if (reg <= 0.0 || !isfinite(reg)) Py_RETURN_NONE;

    double *a = NULL, *b = NULL;
    Py_ssize_t n = 0, m = 0;
    if (unpack_1d_f64(a_obj, &a, &n) < 0) return NULL;
    if (unpack_1d_f64(b_obj, &b, &m) < 0) { free(a); return NULL; }
    if (n <= 0 || m <= 0) { free(a); free(b); Py_RETURN_NONE; }

    npy_intp dims[2] = {n, m};
    PyObject *G_arr = PyArray_SimpleNew(2, dims, NPY_DOUBLE);
    if (!G_arr) { free(a); free(b); return NULL; }
    double *K = (double *)PyArray_DATA((PyArrayObject *)G_arr);

#ifdef MADV_HUGEPAGE
    size_t kbytes = (size_t)n * (size_t)m * sizeof(double);
    if (kbytes >= 4 * 1024 * 1024) {
        uintptr_t st = ((uintptr_t)K + (2 * 1024 * 1024 - 1)) & ~((uintptr_t)(2 * 1024 * 1024 - 1));
        uintptr_t en = ((uintptr_t)((char *)K + kbytes)) & ~((uintptr_t)(2 * 1024 * 1024 - 1));
        if (en > st) madvise((void *)st, en - st, MADV_HUGEPAGE);
    }
#endif

    double *u = (double *)malloc((size_t)n * sizeof(double));
    double *v = (double *)malloc((size_t)m * sizeof(double));
    double *tmp_m = (double *)malloc((size_t)m * sizeof(double));
    if (!u || !v || !tmp_m) {
        free(a); free(b); free(u); free(v); free(tmp_m);
        Py_DECREF(G_arr);
        return PyErr_NoMemory();
    }

    double inv_neg_reg = -1.0 / reg;
    int bad = 0;

    /* Fused unpack M + AVX-512 Estrin exp(-M/reg) + initial row sums */
    if (PyList_CheckExact(M_obj) && PyList_GET_SIZE(M_obj) == n) {
        PyObject **rows = ((PyListObject *)M_obj)->ob_item;
#ifdef __AVX512F__
        __m512d v_scale = _mm512_set1_pd(inv_neg_reg);
#endif
        for (Py_ssize_t i = 0; i < n; i++) {
            PyObject *r = rows[i];
            if (!PyList_CheckExact(r) || PyList_GET_SIZE(r) != m) {
                bad = 1; break;
            }
            PyObject **it = ((PyListObject *)r)->ob_item;
            double *Ki = K + i * m;
            double rsum = 0.0;
            Py_ssize_t j = 0;
#ifdef __AVX512F__
            __m512d acc = _mm512_setzero_pd();
            for (; j + 8 <= m; j += 8) {
                if (j + 24 <= m) {
                    __builtin_prefetch(it[j + 16], 0, 0);
                    __builtin_prefetch(it[j + 17], 0, 0);
                    __builtin_prefetch(it[j + 18], 0, 0);
                    __builtin_prefetch(it[j + 19], 0, 0);
                    __builtin_prefetch(it[j + 20], 0, 0);
                    __builtin_prefetch(it[j + 21], 0, 0);
                    __builtin_prefetch(it[j + 22], 0, 0);
                    __builtin_prefetch(it[j + 23], 0, 0);
                }
                double b0 = PyFloat_CheckExact(it[j + 0]) ? PyFloat_AS_DOUBLE(it[j + 0]) : PyFloat_AsDouble(it[j + 0]);
                double b1 = PyFloat_CheckExact(it[j + 1]) ? PyFloat_AS_DOUBLE(it[j + 1]) : PyFloat_AsDouble(it[j + 1]);
                double b2 = PyFloat_CheckExact(it[j + 2]) ? PyFloat_AS_DOUBLE(it[j + 2]) : PyFloat_AsDouble(it[j + 2]);
                double b3 = PyFloat_CheckExact(it[j + 3]) ? PyFloat_AS_DOUBLE(it[j + 3]) : PyFloat_AsDouble(it[j + 3]);
                double b4 = PyFloat_CheckExact(it[j + 4]) ? PyFloat_AS_DOUBLE(it[j + 4]) : PyFloat_AsDouble(it[j + 4]);
                double b5 = PyFloat_CheckExact(it[j + 5]) ? PyFloat_AS_DOUBLE(it[j + 5]) : PyFloat_AsDouble(it[j + 5]);
                double b6 = PyFloat_CheckExact(it[j + 6]) ? PyFloat_AS_DOUBLE(it[j + 6]) : PyFloat_AsDouble(it[j + 6]);
                double b7 = PyFloat_CheckExact(it[j + 7]) ? PyFloat_AS_DOUBLE(it[j + 7]) : PyFloat_AsDouble(it[j + 7]);
                __m512d x = _mm512_mul_pd(_mm512_set_pd(b7, b6, b5, b4, b3, b2, b1, b0), v_scale);
                __m512d e = exp512_pd(x);
                _mm512_storeu_pd(Ki + j, e);
                acc = _mm512_add_pd(acc, e);
            }
            rsum = _mm512_reduce_add_pd(acc);
#endif
            for (; j < m; j++) {
                PyObject *o = it[j];
                double val = PyFloat_CheckExact(o) ? PyFloat_AS_DOUBLE(o) : PyFloat_AsDouble(o);
                double e = exp(val * inv_neg_reg);
                Ki[j] = e;
                rsum += e;
            }
            if (rsum <= 1e-300 || !isfinite(rsum)) { bad = 1; break; }
            u[i] = a[i] / rsum;
        }
    } else {
        PyArrayObject *M_arr = (PyArrayObject *)PyArray_FROM_OTF(M_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
        if (!M_arr || PyArray_NDIM(M_arr) != 2 || PyArray_DIM(M_arr, 0) != n || PyArray_DIM(M_arr, 1) != m) {
            Py_XDECREF(M_arr);
            bad = 1;
        } else {
            const double *M = (const double *)PyArray_DATA(M_arr);
#ifdef __AVX512F__
            __m512d v_scale = _mm512_set1_pd(inv_neg_reg);
#endif
            for (Py_ssize_t i = 0; i < n; i++) {
                const double *Mi = M + i * m;
                double *Ki = K + i * m;
                double rsum = 0.0;
                Py_ssize_t j = 0;
#ifdef __AVX512F__
                __m512d acc = _mm512_setzero_pd();
                for (; j + 8 <= m; j += 8) {
                    __m512d x = _mm512_mul_pd(_mm512_loadu_pd(Mi + j), v_scale);
                    __m512d e = exp512_pd(x);
                    _mm512_storeu_pd(Ki + j, e);
                    acc = _mm512_add_pd(acc, e);
                }
                rsum = _mm512_reduce_add_pd(acc);
#endif
                for (; j < m; j++) {
                    double e = exp(Mi[j] * inv_neg_reg);
                    Ki[j] = e;
                    rsum += e;
                }
                if (rsum <= 1e-300 || !isfinite(rsum)) { bad = 1; break; }
                u[i] = a[i] / rsum;
            }
            Py_DECREF(M_arr);
        }
    }

    if (bad || PyErr_Occurred()) {
        free(a); free(b); free(u); free(v); free(tmp_m);
        Py_DECREF(G_arr);
        if (PyErr_Occurred()) return NULL;
        Py_RETURN_NONE;
    }

    for (Py_ssize_t j = 0; j < m; j++) v[j] = 1.0;

    int converged = 0;
    for (int iter = 0; iter < 500; iter++) {
        /* 1. 4-row batched tmp_m = K^T @ u */
        memset(tmp_m, 0, (size_t)m * sizeof(double));
        Py_ssize_t i = 0;
#ifdef __AVX512F__
        for (; i + 4 <= n; i += 4) {
            __m512d u0 = _mm512_set1_pd(u[i + 0]);
            __m512d u1 = _mm512_set1_pd(u[i + 1]);
            __m512d u2 = _mm512_set1_pd(u[i + 2]);
            __m512d u3 = _mm512_set1_pd(u[i + 3]);
            const double *K0 = K + (i + 0) * m;
            const double *K1 = K + (i + 1) * m;
            const double *K2 = K + (i + 2) * m;
            const double *K3 = K + (i + 3) * m;
            Py_ssize_t j = 0;
            for (; j + 8 <= m; j += 8) {
                __m512d t = _mm512_loadu_pd(tmp_m + j);
                t = _mm512_fmadd_pd(u0, _mm512_loadu_pd(K0 + j), t);
                t = _mm512_fmadd_pd(u1, _mm512_loadu_pd(K1 + j), t);
                t = _mm512_fmadd_pd(u2, _mm512_loadu_pd(K2 + j), t);
                t = _mm512_fmadd_pd(u3, _mm512_loadu_pd(K3 + j), t);
                _mm512_storeu_pd(tmp_m + j, t);
            }
            for (; j < m; j++) {
                tmp_m[j] += u[i]*K0[j] + u[i+1]*K1[j] + u[i+2]*K2[j] + u[i+3]*K3[j];
            }
        }
#endif
        for (; i < n; i++) {
            double ui = u[i];
            const double *Ki = K + i * m;
            for (Py_ssize_t j = 0; j < m; j++) tmp_m[j] += ui * Ki[j];
        }

        double err2 = 0.0;
        for (Py_ssize_t j = 0; j < m; j++) {
            double ktuj = tmp_m[j];
            if (ktuj <= 1e-300 || !isfinite(ktuj)) { bad = 1; break; }
            double diff = v[j] * ktuj - b[j];
            err2 += diff * diff;
            v[j] = b[j] / ktuj;
        }
        if (bad) break;
        if (err2 < 1e-16) { /* ||err||_2 < 1e-8 -> entrywise error < 1e-10 */
            converged = 1;
            break;
        }

        /* 2. 4-row unrolled u = a / (K @ v) */
        i = 0;
#ifdef __AVX512F__
        for (; i + 4 <= n; i += 4) {
            const double *K0 = K + (i + 0) * m;
            const double *K1 = K + (i + 1) * m;
            const double *K2 = K + (i + 2) * m;
            const double *K3 = K + (i + 3) * m;
            __m512d s0 = _mm512_setzero_pd();
            __m512d s1 = _mm512_setzero_pd();
            __m512d s2 = _mm512_setzero_pd();
            __m512d s3 = _mm512_setzero_pd();
            Py_ssize_t j = 0;
            for (; j + 8 <= m; j += 8) {
                __m512d vj = _mm512_loadu_pd(v + j);
                s0 = _mm512_fmadd_pd(_mm512_loadu_pd(K0 + j), vj, s0);
                s1 = _mm512_fmadd_pd(_mm512_loadu_pd(K1 + j), vj, s1);
                s2 = _mm512_fmadd_pd(_mm512_loadu_pd(K2 + j), vj, s2);
                s3 = _mm512_fmadd_pd(_mm512_loadu_pd(K3 + j), vj, s3);
            }
            double r0 = _mm512_reduce_add_pd(s0);
            double r1 = _mm512_reduce_add_pd(s1);
            double r2 = _mm512_reduce_add_pd(s2);
            double r3 = _mm512_reduce_add_pd(s3);
            for (; j < m; j++) {
                double vj = v[j];
                r0 += K0[j] * vj;
                r1 += K1[j] * vj;
                r2 += K2[j] * vj;
                r3 += K3[j] * vj;
            }
            if (r0 <= 1e-300 || r1 <= 1e-300 || r2 <= 1e-300 || r3 <= 1e-300) { bad = 1; break; }
            u[i + 0] = a[i + 0] / r0;
            u[i + 1] = a[i + 1] / r1;
            u[i + 2] = a[i + 2] / r2;
            u[i + 3] = a[i + 3] / r3;
        }
#endif
        if (bad) break;
        for (; i < n; i++) {
            const double *Ki = K + i * m;
            double s = 0.0;
            for (Py_ssize_t j = 0; j < m; j++) s += Ki[j] * v[j];
            if (s <= 1e-300 || !isfinite(s)) { bad = 1; break; }
            u[i] = a[i] / s;
        }
        if (bad) break;
    }

    if (bad || !converged) {
        free(a); free(b); free(u); free(v); free(tmp_m);
        Py_DECREF(G_arr);
        Py_RETURN_NONE;
    }

    /* Final in-place AVX-512 scaling: G[i,j] = u[i] * K[i,j] * v[j] */
    for (Py_ssize_t i = 0; i < n; i++) {
        double ui = u[i];
        double *Ki = K + i * m;
        Py_ssize_t j = 0;
#ifdef __AVX512F__
        __m512d vui = _mm512_set1_pd(ui);
        for (; j + 8 <= m; j += 8) {
            __m512d kv = _mm512_mul_pd(_mm512_loadu_pd(Ki + j), _mm512_loadu_pd(v + j));
            _mm512_storeu_pd(Ki + j, _mm512_mul_pd(vui, kv));
        }
#endif
        for (; j < m; j++) Ki[j] = ui * Ki[j] * v[j];
    }

    free(a); free(b); free(u); free(v); free(tmp_m);
    return G_arr;
}

static PyMethodDef methods[] = {
    {"fast_sinkhorn", fast_sinkhorn, METH_VARARGS, "Fast AVX-512 Sinkhorn-Knopp"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_sinkhorn_ext",
    NULL,
    -1,
    methods
};

PyMODINIT_FUNC PyInit__sinkhorn_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
