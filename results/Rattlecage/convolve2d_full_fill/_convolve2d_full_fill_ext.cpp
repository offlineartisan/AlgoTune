#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <fftw3.h>
#include <unordered_map>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>

struct PlanEntry {
    int P, Q;
    int Qh; // Q/2 + 1
    double* buf_a;
    double* buf_b;
    fftw_complex* freq_a;
    fftw_complex* freq_b;
    fftw_plan plan_a;
    fftw_plan plan_b;
    fftw_plan plan_inv;
};

static std::unordered_map<uint64_t, PlanEntry> g_plans;

static int next_smooth(int n, bool even_only) {
    if (n <= 1) return even_only ? 2 : 1;
    int best = 1 << 30;
    for (int p7 = 1; p7 < best; p7 *= 7) {
        for (int p5 = p7; p5 < best; p5 *= 5) {
            for (int p3 = p5; p3 < best; p3 *= 3) {
                int v = p3;
                if (even_only && (v & 1)) v <<= 1;
                while (v < n) v <<= 1;
                if (v < best) best = v;
                if (p3 >= n) break;
            }
            if (p5 >= n) break;
        }
        if (p7 >= n) break;
    }
    return best;
}

static PlanEntry& get_plan(int P, int Q) {
    uint64_t key = ((uint64_t)(uint32_t)P << 32) | (uint32_t)Q;
    auto it = g_plans.find(key);
    if (it != g_plans.end()) return it->second;

    PlanEntry e;
    e.P = P;
    e.Q = Q;
    e.Qh = Q / 2 + 1;
    e.buf_a = fftw_alloc_real((size_t)P * Q);
    e.buf_b = fftw_alloc_real((size_t)P * Q);
    e.freq_a = fftw_alloc_complex((size_t)P * e.Qh);
    e.freq_b = fftw_alloc_complex((size_t)P * e.Qh);
    unsigned flags = FFTW_MEASURE;
    e.plan_a = fftw_plan_dft_r2c_2d(P, Q, e.buf_a, e.freq_a, flags);
    e.plan_b = fftw_plan_dft_r2c_2d(P, Q, e.buf_b, e.freq_b, flags);
    e.plan_inv = fftw_plan_dft_c2r_2d(P, Q, e.freq_a, e.buf_a, flags);
    auto res = g_plans.emplace(key, e);
    return res.first->second;
}

static PyObject* convolve2d_full(PyObject* self, PyObject* args) {
    PyObject *a_obj, *b_obj;
    if (!PyArg_ParseTuple(args, "OO", &a_obj, &b_obj)) return NULL;

    PyArrayObject* a = (PyArrayObject*)PyArray_FROM_OTF(a_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    PyArrayObject* b = (PyArrayObject*)PyArray_FROM_OTF(b_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    if (!a || !b) {
        Py_XDECREF(a); Py_XDECREF(b);
        return NULL;
    }

    int m1 = (int)PyArray_DIM(a, 0), n1 = (int)PyArray_DIM(a, 1);
    int m2 = (int)PyArray_DIM(b, 0), n2 = (int)PyArray_DIM(b, 1);
    int out_m = m1 + m2 - 1;
    int out_n = n1 + n2 - 1;

    npy_intp out_dims[2] = {out_m, out_n};
    PyArrayObject* out = (PyArrayObject*)PyArray_SimpleNew(2, out_dims, NPY_DOUBLE);
    if (!out) {
        Py_DECREF(a); Py_DECREF(b);
        return NULL;
    }

    const double* pa = (const double*)PyArray_DATA(a);
    const double* pb = (const double*)PyArray_DATA(b);
    double* po = (double*)PyArray_DATA(out);

    // Direct path for very small kernels
    if ((long long)m2 * n2 <= 36 || (long long)m1 * n1 <= 36) {
        std::memset(po, 0, (size_t)out_m * out_n * sizeof(double));
        for (int i1 = 0; i1 < m1; ++i1) {
            const double* ra = pa + (size_t)i1 * n1;
            for (int i2 = 0; i2 < m2; ++i2) {
                const double* rb = pb + (size_t)i2 * n2;
                double* ro = po + (size_t)(i1 + i2) * out_n;
                for (int j2 = 0; j2 < n2; ++j2) {
                    double bv = rb[j2];
                    double* dst = ro + j2;
                    for (int j1 = 0; j1 < n1; ++j1) {
                        dst[j1] += ra[j1] * bv;
                    }
                }
            }
        }
        Py_DECREF(a); Py_DECREF(b);
        return (PyObject*)out;
    }

    int P = next_smooth(out_m, false);
    int Q = next_smooth(out_n, true);
    PlanEntry& pe = get_plan(P, Q);

    // Zero-pad A into buf_a
    double* ba = pe.buf_a;
    for (int i = 0; i < m1; ++i) {
        std::memcpy(ba + (size_t)i * Q, pa + (size_t)i * n1, (size_t)n1 * sizeof(double));
        if (Q > n1) std::memset(ba + (size_t)i * Q + n1, 0, (size_t)(Q - n1) * sizeof(double));
    }
    if (P > m1) std::memset(ba + (size_t)m1 * Q, 0, (size_t)(P - m1) * Q * sizeof(double));

    // Zero-pad B into buf_b
    double* bb = pe.buf_b;
    for (int i = 0; i < m2; ++i) {
        std::memcpy(bb + (size_t)i * Q, pb + (size_t)i * n2, (size_t)n2 * sizeof(double));
        if (Q > n2) std::memset(bb + (size_t)i * Q + n2, 0, (size_t)(Q - n2) * sizeof(double));
    }
    if (P > m2) std::memset(bb + (size_t)m2 * Q, 0, (size_t)(P - m2) * Q * sizeof(double));

    fftw_execute(pe.plan_a);
    fftw_execute(pe.plan_b);

    // Pointwise complex multiply + scale by 1/(P*Q)
    const double inv_scale = 1.0 / ((double)P * (double)Q);
    const size_t nfreq = (size_t)P * pe.Qh;
    double* __restrict__ fa = (double*)pe.freq_a;
    const double* __restrict__ fb = (const double*)pe.freq_b;
    for (size_t k = 0; k < nfreq; ++k) {
        double ar = fa[2 * k];
        double ai = fa[2 * k + 1];
        double br = fb[2 * k];
        double bi = fb[2 * k + 1];
        fa[2 * k]     = (ar * br - ai * bi) * inv_scale;
        fa[2 * k + 1] = (ar * bi + ai * br) * inv_scale;
    }

    fftw_execute(pe.plan_inv);

    for (int i = 0; i < out_m; ++i) {
        std::memcpy(po + (size_t)i * out_n, ba + (size_t)i * Q, (size_t)out_n * sizeof(double));
    }

    Py_DECREF(a);
    Py_DECREF(b);
    return (PyObject*)out;
}

static PyMethodDef Methods[] = {
    {"convolve2d_full", convolve2d_full, METH_VARARGS, "Fast FFTW3 2D full convolution."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_convolve2d_full_fill_ext",
    NULL,
    -1,
    Methods
};

PyMODINIT_FUNC PyInit__convolve2d_full_fill_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
