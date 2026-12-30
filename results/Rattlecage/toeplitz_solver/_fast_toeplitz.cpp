#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <immintrin.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

static bool extract_double_vec(PyObject *obj, std::vector<double> &out) {
    if (PyList_CheckExact(obj)) {
        Py_ssize_t n = PyList_GET_SIZE(obj);
        out.resize(n);
        PyObject **items = ((PyListObject *)obj)->ob_item;
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject *o = items[i];
            if (PyFloat_CheckExact(o)) {
                out[i] = PyFloat_AS_DOUBLE(o);
            } else {
                double v = PyFloat_AsDouble(o);
                if (v == -1.0 && PyErr_Occurred()) return false;
                out[i] = v;
            }
        }
        return true;
    }
    PyArrayObject *arr = (PyArrayObject *)PyArray_FROM_OTF(
        obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!arr) return false;
    Py_ssize_t n = PyArray_SIZE(arr);
    out.resize(n);
    std::memcpy(out.data(), PyArray_DATA(arr), (size_t)n * sizeof(double));
    Py_DECREF(arr);
    return true;
}

static PyObject *fast_solve_toeplitz(PyObject *self, PyObject *args) {
    PyObject *c_obj, *r_obj, *b_obj;
    if (!PyArg_ParseTuple(args, "OOO", &c_obj, &r_obj, &b_obj)) return NULL;

    std::vector<double> c, r, b;
    if (!extract_double_vec(c_obj, c) || !extract_double_vec(r_obj, r) || !extract_double_vec(b_obj, b)) {
        return NULL;
    }
    int n = (int)b.size();
    if ((int)c.size() != n || (int)r.size() != n || n == 0) {
        Py_RETURN_NONE;
    }

    npy_intp dims[1] = {n};
    PyArrayObject *x_arr = (PyArrayObject *)PyArray_SimpleNew(1, dims, NPY_DOUBLE);
    if (!x_arr) return NULL;
    double *x = (double *)PyArray_DATA(x_arr);

    if (n == 1) {
        if (c[0] == 0.0) { Py_DECREF(x_arr); Py_RETURN_NONE; }
        x[0] = b[0] / c[0];
        return (PyObject *)x_arr;
    }
    if (c[0] == 0.0) {
        Py_DECREF(x_arr);
        Py_RETURN_NONE;
    }

    // c_rev[i] = c[n - 1 - i] so c[k - j] = c_rev[n - 1 - k + j] (contiguous forward load!)
    std::vector<double> c_rev(n);
    for (int i = 0; i < n; ++i) c_rev[i] = c[n - 1 - i];

    double *g = (double *)std::aligned_alloc(64, (((size_t)n * sizeof(double) + 63) & ~63ULL));
    double *h_cur = (double *)std::aligned_alloc(64, (((size_t)(n + 8) * sizeof(double) + 63) & ~63ULL));
    double *h_nxt = (double *)std::aligned_alloc(64, (((size_t)(n + 8) * sizeof(double) + 63) & ~63ULL));
    if (!g || !h_cur || !h_nxt) {
        std::free(g); std::free(h_cur); std::free(h_nxt);
        Py_DECREF(x_arr);
        return PyErr_NoMemory();
    }

    double inv_c0 = 1.0 / c[0];
    x[0] = b[0] * inv_c0;
    g[0] = -c[1] * inv_c0;
    h_cur[0] = -r[1] * inv_c0;
    double delta = c[0] * (1.0 - g[0] * h_cur[0]);

    // Dot products for k = 1:
    double sx = c[1] * x[0];
    double sg = c[1] * g[0];
    double sh = r[1] * h_cur[0];

    const double *r_ptr = r.data();
    const double *crev_ptr = c_rev.data();

    for (int k = 1; k < n - 1; ++k) {
        if (std::fabs(delta) < 1e-30) {
            std::free(g); std::free(h_cur); std::free(h_nxt);
            Py_DECREF(x_arr);
            Py_RETURN_NONE;
        }
        double inv_d = 1.0 / delta;
        double alpha = (b[k] - sx) * inv_d;
        double mu_g  = (-c[k + 1] - sg) * inv_d;
        double mu_h  = (-r[k + 1] - sh) * inv_d;

        // Next step's k_next = k + 1:
        // c[k+1 - j] = crev_ptr[n - 2 - k + j]
        // r[j + 2]   = r_ptr[j + 2]  (since h_nxt[j+1] aligns with r[j+2])
        const double *cr_next = crev_ptr + (n - 2 - k);
        const double *r_next  = r_ptr + 2;

        h_nxt[0] = mu_h;
        double *h_nxt1 = h_nxt + 1;

        double nsx = 0.0, nsg = 0.0, nsh = 0.0;
        int j = 0;

#ifdef __AVX512F__
        const __m512d valpha = _mm512_set1_pd(alpha);
        const __m512d vmug   = _mm512_set1_pd(mu_g);
        const __m512d vmuh   = _mm512_set1_pd(mu_h);
        __m512d vsx0 = _mm512_setzero_pd(), vsx1 = _mm512_setzero_pd();
        __m512d vsg0 = _mm512_setzero_pd(), vsg1 = _mm512_setzero_pd();
        __m512d vsh0 = _mm512_setzero_pd(), vsh1 = _mm512_setzero_pd();

        for (; j + 16 <= k; j += 16) {
            __m512d x0 = _mm512_loadu_pd(x + j);
            __m512d g0 = _mm512_loadu_pd(g + j);
            __m512d h0 = _mm512_loadu_pd(h_cur + j);
            __m512d x1 = _mm512_loadu_pd(x + j + 8);
            __m512d g1 = _mm512_loadu_pd(g + j + 8);
            __m512d h1 = _mm512_loadu_pd(h_cur + j + 8);

            __m512d nx0 = _mm512_fmadd_pd(valpha, h0, x0);
            __m512d ng0 = _mm512_fmadd_pd(vmug,   h0, g0);
            __m512d nh0 = _mm512_fmadd_pd(vmuh,   g0, h0);
            __m512d nx1 = _mm512_fmadd_pd(valpha, h1, x1);
            __m512d ng1 = _mm512_fmadd_pd(vmug,   h1, g1);
            __m512d nh1 = _mm512_fmadd_pd(vmuh,   g1, h1);

            _mm512_storeu_pd(x + j, nx0);
            _mm512_storeu_pd(g + j, ng0);
            _mm512_storeu_pd(h_nxt1 + j, nh0);
            _mm512_storeu_pd(x + j + 8, nx1);
            _mm512_storeu_pd(g + j + 8, ng1);
            _mm512_storeu_pd(h_nxt1 + j + 8, nh1);

            __m512d cr0 = _mm512_loadu_pd(cr_next + j);
            __m512d rn0 = _mm512_loadu_pd(r_next + j);
            __m512d cr1 = _mm512_loadu_pd(cr_next + j + 8);
            __m512d rn1 = _mm512_loadu_pd(r_next + j + 8);

            vsx0 = _mm512_fmadd_pd(cr0, nx0, vsx0);
            vsg0 = _mm512_fmadd_pd(cr0, ng0, vsg0);
            vsh0 = _mm512_fmadd_pd(rn0, nh0, vsh0);
            vsx1 = _mm512_fmadd_pd(cr1, nx1, vsx1);
            vsg1 = _mm512_fmadd_pd(cr1, ng1, vsg1);
            vsh1 = _mm512_fmadd_pd(rn1, nh1, vsh1);
        }
        for (; j + 8 <= k; j += 8) {
            __m512d x0 = _mm512_loadu_pd(x + j);
            __m512d g0 = _mm512_loadu_pd(g + j);
            __m512d h0 = _mm512_loadu_pd(h_cur + j);

            __m512d nx0 = _mm512_fmadd_pd(valpha, h0, x0);
            __m512d ng0 = _mm512_fmadd_pd(vmug,   h0, g0);
            __m512d nh0 = _mm512_fmadd_pd(vmuh,   g0, h0);

            _mm512_storeu_pd(x + j, nx0);
            _mm512_storeu_pd(g + j, ng0);
            _mm512_storeu_pd(h_nxt1 + j, nh0);

            __m512d cr0 = _mm512_loadu_pd(cr_next + j);
            __m512d rn0 = _mm512_loadu_pd(r_next + j);

            vsx0 = _mm512_fmadd_pd(cr0, nx0, vsx0);
            vsg0 = _mm512_fmadd_pd(cr0, ng0, vsg0);
            vsh0 = _mm512_fmadd_pd(rn0, nh0, vsh0);
        }
        nsx = _mm512_reduce_add_pd(_mm512_add_pd(vsx0, vsx1));
        nsg = _mm512_reduce_add_pd(_mm512_add_pd(vsg0, vsg1));
        nsh = _mm512_reduce_add_pd(_mm512_add_pd(vsh0, vsh1));
#endif
        for (; j < k; ++j) {
            double hj = h_cur[j];
            double gj = g[j];
            double nx = x[j] + alpha * hj;
            double ng = gj + mu_g * hj;
            double nh = hj + mu_h * gj;
            x[j] = nx;
            g[j] = ng;
            h_nxt1[j] = nh;
            double cr = cr_next[j];
            nsx += cr * nx;
            nsg += cr * ng;
            nsh += r_next[j] * nh;
        }

        x[k] = alpha;
        g[k] = mu_g;
        // Boundary terms for step k+1:
        // j=k for x and g uses c[1]
        // j=0 for h_nxt uses r[1]
        sx = nsx + c[1] * alpha;
        sg = nsg + c[1] * mu_g;
        sh = nsh + r[1] * mu_h;

        delta *= (1.0 - mu_g * mu_h);
        double *tmp = h_cur;
        h_cur = h_nxt;
        h_nxt = tmp;
    }

    // Final step k = n - 1: only update x
    if (std::fabs(delta) < 1e-30) {
        std::free(g); std::free(h_cur); std::free(h_nxt);
        Py_DECREF(x_arr);
        Py_RETURN_NONE;
    }
    double alpha = (b[n - 1] - sx) / delta;
    int j = 0;
#ifdef __AVX512F__
    __m512d valpha = _mm512_set1_pd(alpha);
    for (; j + 8 <= n - 1; j += 8) {
        __m512d x0 = _mm512_loadu_pd(x + j);
        __m512d h0 = _mm512_loadu_pd(h_cur + j);
        _mm512_storeu_pd(x + j, _mm512_fmadd_pd(valpha, h0, x0));
    }
#endif
    for (; j < n - 1; ++j) {
        x[j] += alpha * h_cur[j];
    }
    x[n - 1] = alpha;

    std::free(g);
    std::free(h_cur);
    std::free(h_nxt);
    return (PyObject *)x_arr;
}

static PyMethodDef Methods[] = {
    {"solve_toeplitz", fast_solve_toeplitz, METH_VARARGS, "Fast fused 1-pass AVX-512 Levinson-Durbin"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_fast_toeplitz", NULL, -1, Methods
};

PyMODINIT_FUNC PyInit__fast_toeplitz(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
