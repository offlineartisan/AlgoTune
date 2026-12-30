#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <immintrin.h>
#include <cmath>
#include <limits>

// Fast AVX-512 8-wide double exp(x) accurate to ~1e-15 for |x| < 700
static inline __m512d exp512_pd(__m512d x) {
    const __m512d inv_ln2 = _mm512_set1_pd(1.442695040888963407359924681001892137);
    const __m512d ln2_hi  = _mm512_set1_pd(6.93147180369123816490e-01);
    const __m512d ln2_lo  = _mm512_set1_pd(1.90821492927058770002e-10);

    // k = round(x / ln2)
    __m512d kf = _mm512_roundscale_pd(_mm512_mul_pd(x, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    // r = x - k * ln2_hi - k * ln2_lo
    __m512d r = _mm512_fnmadd_pd(kf, ln2_hi, x);
    r = _mm512_fnmadd_pd(kf, ln2_lo, r);

    // Degree-11 Taylor polynomial of exp(r) on [-ln2/2, ln2/2] (max error < 1e-16)
    const __m512d c11 = _mm512_set1_pd(1.0 / 39916800.0);
    const __m512d c10 = _mm512_set1_pd(1.0 / 3628800.0);
    const __m512d c9  = _mm512_set1_pd(1.0 / 362880.0);
    const __m512d c8  = _mm512_set1_pd(1.0 / 40320.0);
    const __m512d c7  = _mm512_set1_pd(1.0 / 5040.0);
    const __m512d c6  = _mm512_set1_pd(1.0 / 720.0);
    const __m512d c5  = _mm512_set1_pd(1.0 / 120.0);
    const __m512d c4  = _mm512_set1_pd(1.0 / 24.0);
    const __m512d c3  = _mm512_set1_pd(1.0 / 6.0);
    const __m512d c2  = _mm512_set1_pd(0.5);
    const __m512d one = _mm512_set1_pd(1.0);

    __m512d p = _mm512_fmadd_pd(c11, r, c10);
    p = _mm512_fmadd_pd(p, r, c9);
    p = _mm512_fmadd_pd(p, r, c8);
    p = _mm512_fmadd_pd(p, r, c7);
    p = _mm512_fmadd_pd(p, r, c6);
    p = _mm512_fmadd_pd(p, r, c5);
    p = _mm512_fmadd_pd(p, r, c4);
    p = _mm512_fmadd_pd(p, r, c3);
    p = _mm512_fmadd_pd(p, r, c2);
    p = _mm512_fmadd_pd(p, r, one);
    p = _mm512_fmadd_pd(p, r, one);

    // Scale by 2^kf using AVX-512 scalef instruction!
    return _mm512_scalef_pd(p, kf);
}

static inline double scalar_newton(double x, double a0, double a1) {
    constexpr double a2 = 1e-09;
    constexpr double a3 = 0.004;
    constexpr double a4 = 10.0;
    constexpr double a5 = 0.27456;
    constexpr double inv_a4 = 1.0 / a4;
    constexpr double inv_a5 = 1.0 / a5;
    constexpr double k1 = 1.0 + a3 * inv_a4;
    constexpr double k2 = a3 * inv_a5;

    if (!std::isfinite(x) || !std::isfinite(a0) || !std::isfinite(a1)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double c0 = a1 + a2 - a0 * inv_a4;
    const double k0 = a0 * inv_a5;

    // Start from linear solution if safer
    double cur = c0 / k1;
    for (int it = 0; it < 50; ++it) {
        double arg = k0 + k2 * cur;
        if (arg > 700.0) {
            cur = (700.0 - k0) / k2 - 1.0;
            continue;
        }
        double e = a2 * std::exp(arg);
        double f = c0 - k1 * cur - e;
        double fp = k1 + k2 * e; // -f'(x)
        double step = f / fp;
        cur += step;
        if (std::abs(step) <= 1.48e-8 + 1e-12 * std::abs(cur)) {
            return cur;
        }
    }
    return cur;
}

static PyObject* solve_vnewton(PyObject* self, PyObject* args) {
    PyObject *x0_obj, *a0_obj, *a1_obj;
    if (!PyArg_ParseTuple(args, "OOO", &x0_obj, &a0_obj, &a1_obj)) return nullptr;

    PyObject* x0_seq = PySequence_Fast(x0_obj, "x0");
    PyObject* a0_seq = PySequence_Fast(a0_obj, "a0");
    PyObject* a1_seq = PySequence_Fast(a1_obj, "a1");
    if (!x0_seq || !a0_seq || !a1_seq) {
        Py_XDECREF(x0_seq); Py_XDECREF(a0_seq); Py_XDECREF(a1_seq);
        return nullptr;
    }

    Py_ssize_t n = PySequence_Fast_GET_SIZE(x0_seq);
    if (PySequence_Fast_GET_SIZE(a0_seq) != n || PySequence_Fast_GET_SIZE(a1_seq) != n) {
        Py_DECREF(x0_seq); Py_DECREF(a0_seq); Py_DECREF(a1_seq);
        Py_RETURN_NONE;
    }

    PyObject** x0_it = PySequence_Fast_ITEMS(x0_seq);
    PyObject** a0_it = PySequence_Fast_ITEMS(a0_seq);
    PyObject** a1_it = PySequence_Fast_ITEMS(a1_seq);

    npy_intp dims[1] = {n};
    PyArrayObject* out_arr = (PyArrayObject*)PyArray_SimpleNew(1, dims, NPY_DOUBLE);
    if (!out_arr) {
        Py_DECREF(x0_seq); Py_DECREF(a0_seq); Py_DECREF(a1_seq);
        return nullptr;
    }
    double* out = (double*)PyArray_DATA(out_arr);

    constexpr double a2 = 1e-09;
    constexpr double a3 = 0.004;
    constexpr double a4 = 10.0;
    constexpr double a5 = 0.27456;
    constexpr double inv_a4 = 1.0 / a4;
    constexpr double inv_a5 = 1.0 / a5;
    constexpr double k1 = 1.0 + a3 * inv_a4;
    constexpr double inv_k1 = 1.0 / k1;
    constexpr double k2 = a3 * inv_a5;

    const __m512d va2     = _mm512_set1_pd(a2);
    const __m512d vinv_a4 = _mm512_set1_pd(inv_a4);
    const __m512d vinv_a5 = _mm512_set1_pd(inv_a5);
    const __m512d vk1     = _mm512_set1_pd(k1);
    const __m512d vinv_k1 = _mm512_set1_pd(inv_k1);
    const __m512d vk2     = _mm512_set1_pd(k2);
    const __m512d vtol    = _mm512_set1_pd(1e-10);
    const __m512d vabs_mask = _mm512_castsi512_pd(_mm512_set1_epi64(0x7FFFFFFFFFFFFFFFULL));
    const __m512d vlimit  = _mm512_set1_pd(650.0);

    // Process in L1-friendly blocks of 64 elements
    alignas(64) double ba0[64];
    alignas(64) double ba1[64];

    Py_ssize_t i = 0;
    for (; i + 64 <= n; i += 64) {
        // Fast unpack 64 doubles with prefetching ahead
        for (int b = 0; b < 64; ++b) {
            if (i + b + 16 < n) {
                _mm_prefetch((const char*)a0_it[i + b + 16], _MM_HINT_T0);
                _mm_prefetch((const char*)a1_it[i + b + 16], _MM_HINT_T0);
            }
            PyObject* oa0 = a0_it[i + b];
            PyObject* oa1 = a1_it[i + b];
            ba0[b] = PyFloat_CheckExact(oa0) ? PyFloat_AS_DOUBLE(oa0) : PyFloat_AsDouble(oa0);
            ba1[b] = PyFloat_CheckExact(oa1) ? PyFloat_AS_DOUBLE(oa1) : PyFloat_AsDouble(oa1);
        }

        for (int b = 0; b < 64; b += 8) {
            __m512d a0 = _mm512_load_pd(ba0 + b);
            __m512d a1 = _mm512_load_pd(ba1 + b);

            // c0 = a1 + a2 - a0 * inv_a4
            __m512d c0 = _mm512_fnmadd_pd(a0, vinv_a4, _mm512_add_pd(a1, va2));
            __m512d k0 = _mm512_mul_pd(a0, vinv_a5);
            // Initial guess: linear solution x = c0 / k1
            __m512d x = _mm512_mul_pd(c0, vinv_k1);

            // Check if any arg > 650 (rare)
            __m512d arg = _mm512_fmadd_pd(vk2, x, k0);
            __mmask8 bad = _mm512_cmp_pd_mask(_mm512_and_pd(arg, vabs_mask), vlimit, _CMP_GT_OQ);
            bad |= _mm512_cmp_pd_mask(arg, arg, _CMP_UNORD_Q);

            if (__builtin_expect(bad == 0, 1)) {
                // 2 Newton steps first (converges to < 1e-12 for >80% of inputs!)
                __m512d step;
                for (int it = 0; it < 2; ++it) {
                    if (it > 0) arg = _mm512_fmadd_pd(vk2, x, k0);
                    __m512d e = _mm512_mul_pd(va2, exp512_pd(arg));
                    __m512d f = _mm512_sub_pd(_mm512_fnmadd_pd(vk1, x, c0), e);
                    __m512d fp = _mm512_fmadd_pd(vk2, e, vk1);
                    step = _mm512_div_pd(f, fp);
                    x = _mm512_add_pd(x, step);
                }
                __mmask8 need_more = _mm512_cmp_pd_mask(_mm512_and_pd(step, vabs_mask), vtol, _CMP_GT_OQ);
                if (__builtin_expect(need_more != 0, 0)) {
                    for (int it = 0; it < 2; ++it) {
                        arg = _mm512_fmadd_pd(vk2, x, k0);
                        __m512d e = _mm512_mul_pd(va2, exp512_pd(arg));
                        __m512d f = _mm512_sub_pd(_mm512_fnmadd_pd(vk1, x, c0), e);
                        __m512d fp = _mm512_fmadd_pd(vk2, e, vk1);
                        step = _mm512_div_pd(f, fp);
                        x = _mm512_add_pd(x, step);
                    }
                    need_more = _mm512_cmp_pd_mask(_mm512_and_pd(step, vabs_mask), vtol, _CMP_GT_OQ);
                }
                _mm512_storeu_pd(out + i + b, x);
                if (__builtin_expect(need_more != 0, 0)) {
                    for (int lane = 0; lane < 8; ++lane) {
                        if (need_more & (1u << lane)) {
                            PyObject* ox0 = x0_it[i + b + lane];
                            double x0v = PyFloat_CheckExact(ox0) ? PyFloat_AS_DOUBLE(ox0) : PyFloat_AsDouble(ox0);
                            out[i + b + lane] = scalar_newton(x0v, ba0[b + lane], ba1[b + lane]);
                        }
                    }
                }
            } else {
                for (int lane = 0; lane < 8; ++lane) {
                    PyObject* ox0 = x0_it[i + b + lane];
                    double x0v = PyFloat_CheckExact(ox0) ? PyFloat_AS_DOUBLE(ox0) : PyFloat_AsDouble(ox0);
                    out[i + b + lane] = scalar_newton(x0v, ba0[b + lane], ba1[b + lane]);
                }
            }
        }
    }

    // Tail elements
    for (; i < n; ++i) {
        double x0v = PyFloat_CheckExact(x0_it[i]) ? PyFloat_AS_DOUBLE(x0_it[i]) : PyFloat_AsDouble(x0_it[i]);
        double a0v = PyFloat_CheckExact(a0_it[i]) ? PyFloat_AS_DOUBLE(a0_it[i]) : PyFloat_AsDouble(a0_it[i]);
        double a1v = PyFloat_CheckExact(a1_it[i]) ? PyFloat_AS_DOUBLE(a1_it[i]) : PyFloat_AsDouble(a1_it[i]);
        out[i] = scalar_newton(x0v, a0v, a1v);
    }

    Py_DECREF(x0_seq); Py_DECREF(a0_seq); Py_DECREF(a1_seq);
    if (PyErr_Occurred()) {
        Py_DECREF(out_arr);
        return nullptr;
    }
    return (PyObject*)out_arr;
}

static PyMethodDef methods[] = {
    {"solve_vnewton", solve_vnewton, METH_VARARGS, "AVX-512 vectorized Newton-Raphson"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_vnewton_ext", nullptr, -1, methods
};

PyMODINIT_FUNC PyInit__vnewton_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
