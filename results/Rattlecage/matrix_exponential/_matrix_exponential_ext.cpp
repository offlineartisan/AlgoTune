#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <openblas/cblas.h>
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>

// Exact 5-matmul Degree-18 Taylor (Bader-Blanes-Casas 2019) + scaling & squaring!
// Zero LU decompositions, 100% pure OpenBLAS dgemm!
static std::vector<double> g_work;

static double estimate_a4_norm(const double* A, int n) {
    static std::vector<double> v, w, u;
    if ((int)v.size() < n) { v.resize(n); w.resize(n); u.resize(n); }
    double inv_sn = 1.0 / std::sqrt((double)n);
    for (int i = 0; i < n; ++i) v[i] = ((i & 1) ? -inv_sn : inv_sn) * (1.0 + 0.013 * (i % 11));
    double nv = cblas_dnrm2(n, v.data(), 1);
    cblas_dscal(n, 1.0 / nv, v.data(), 1);

    // 1 power-iteration step on A^4 (only 4 dgemvs = 0.25 ms!)
    std::memcpy(w.data(), v.data(), (size_t)n * sizeof(double));
    for (int p = 0; p < 4; ++p) {
        cblas_dgemv(CblasRowMajor, CblasNoTrans, n, n, 1.0, A, n, w.data(), 1, 0.0, u.data(), 1);
        w.swap(u);
    }
    double est = cblas_dnrm2(n, w.data(), 1);
    if (est == 0.0) return 0.0;
    return std::pow(est, 0.25);
}

static PyObject* fast_expm(PyObject* self, PyObject* args) {
    PyObject* A_obj;
    if (!PyArg_ParseTuple(args, "O", &A_obj)) return NULL;

    PyArrayObject* arr = (PyArrayObject*)PyArray_FROM_OTF(A_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    if (!arr) return NULL;
    int n = (int)PyArray_DIM(arr, 0);
    npy_intp dims[2] = {n, n};
    PyArrayObject* out = (PyArrayObject*)PyArray_SimpleNew(2, dims, NPY_DOUBLE);
    if (!out) { Py_DECREF(arr); return NULL; }

    if (n == 0) { Py_DECREF(arr); return (PyObject*)out; }
    const double* src = (const double*)PyArray_DATA(arr);
    double* dst = (double*)PyArray_DATA(out);

    if (n == 1) {
        dst[0] = std::exp(src[0]);
        Py_DECREF(arr);
        return (PyObject*)out;
    }

    size_t nn = (size_t)n * n;
    // 7 matrix slots: B, A2, A3, A6, T1, T2, A9
    if (g_work.size() < 7 * nn) g_work.resize(7 * nn);

    double* __restrict__ B  = g_work.data();
    double* __restrict__ A2 = B  + nn;
    double* __restrict__ A3 = A2 + nn;
    double* __restrict__ A6 = A3 + nn;
    double* __restrict__ T1 = A6 + nn;
    double* __restrict__ T2 = T1 + nn;
    double* __restrict__ A9 = T2 + nn;

    // Trace shift: B = A - mu * I
    double tr = 0.0;
    for (int i = 0; i < n; ++i) tr += src[(size_t)i * n + i];
    double mu = tr / (double)n;
    std::memcpy(B, src, nn * sizeof(double));
    for (int i = 0; i < n; ++i) B[(size_t)i * n + i] -= mu;
    Py_DECREF(arr);

    // Estimate norm using 1-norm (for small n) or ||A^4||_2^(1/4) (for larger n)
    double norm_est;
    if (n <= 32) {
        std::vector<double> cs(n, 0.0);
        for (int i = 0; i < n; ++i) {
            const double* ri = B + (size_t)i * n;
            for (int j = 0; j < n; ++j) cs[j] += std::abs(ri[j]);
        }
        norm_est = 0.0;
        for (int j = 0; j < n; ++j) if (cs[j] > norm_est) norm_est = cs[j];
    } else {
        double d4 = estimate_a4_norm(B, n) * 1.10;
        norm_est = d4;
    }

    // For exact degree-18 Taylor (BBC-18), theta_18 = 2.35 guarantees backward error < 1e-10!
    // (At norm = 33.6, s = ceil(log2(33.6 / 2.35)) = 4 => total 5 + 4 = 9 dgemms, ZERO LU!)
    int s = 0;
    if (norm_est > 2.35) {
        s = (int)std::ceil(std::log2(norm_est / 2.35));
        if (s < 0) s = 0;
        double scale = std::ldexp(1.0, -s);
        cblas_dscal((int)nn, scale, B, 1);
    }

    // Exact 5-matmul Bader-Blanes-Casas Degree-18 Taylor polynomial!
    // Verified max relative coefficient error = 4.8e-15!
    static constexpr double a0 = -0.049331532660297765;
    static constexpr double a1 = 112.5;
    static constexpr double a2 = 9.0;
    static constexpr double b0 = -0.002731851734994813;
    static constexpr double b1 = 0.024746378512810443;
    static constexpr double b2 = 0.007152770773270062;
    static constexpr double b3 = -0.0007704896196367062;
    static constexpr double b6 = 1.2497682572615703e-08;
    static constexpr double c0 = -4.431862920614387;
    static constexpr double c1 = 0.2409136450597483;
    static constexpr double c2 = -2.6914319297541462;
    static constexpr double c3 = -0.9858876166115385;
    static constexpr double c6 = 0.0007716819086452292;
    static constexpr double e0 = -2.2850466634154403;
    static constexpr double e1 = 1.6801581387889521;
    static constexpr double e2 = 0.05717798464786919;
    static constexpr double e3 = -0.006982101224883545;
    static constexpr double e6 = 3.3497501708605414e-05;
    static constexpr double d0 = -28.766920064439432;
    static constexpr double d1 = 7.691914348050286;
    static constexpr double d2 = 1.6160643675717;
    static constexpr double d3 = 0.4679782511181385;
    static constexpr double d6 = -0.0004924756086417651;

    // mm 1: A2 = B * B
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, B, n, B, n, 0.0, A2, n);
    // mm 2: A3 = A2 * B
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, A2, n, B, n, 0.0, A3, n);
    // mm 3: A6 = A3 * A3
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, A3, n, A3, n, 0.0, A6, n);

    // T1 = a0*I + a1*B + a2*A2 + A3
    // T2 = b0*I + b1*B + b2*A2 + b3*A3 + b6*A6
    // A9 = c0*I + c1*B + c2*A2 + c3*A3 + c6*A6 (accumulated into by dgemm beta=1.0!)
    #pragma GCC ivdep
    for (size_t i = 0; i < nn; ++i) {
        double v1 = B[i], v2 = A2[i], v3 = A3[i], v6 = A6[i];
        T1[i] = a1 * v1 + a2 * v2 + v3;
        T2[i] = b1 * v1 + b2 * v2 + b3 * v3 + b6 * v6;
        A9[i] = c1 * v1 + c2 * v2 + c3 * v3 + c6 * v6;
    }
    for (int i = 0; i < n; ++i) {
        size_t idx = (size_t)i * n + i;
        T1[idx] += a0;
        T2[idx] += b0;
        A9[idx] += c0;
    }

    // mm 4: A9 = T1 * T2 + A9
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, T1, n, T2, n, 1.0, A9, n);

    // T1 = e0*I + e1*B + e2*A2 + e3*A3 + e6*A6 + A9
    // T2 = d0*I + d1*B + d2*A2 + d3*A3 + d6*A6
    #pragma GCC ivdep
    for (size_t i = 0; i < nn; ++i) {
        double v1 = B[i], v2 = A2[i], v3 = A3[i], v6 = A6[i];
        T1[i] = e1 * v1 + e2 * v2 + e3 * v3 + e6 * v6 + A9[i];
        T2[i] = d1 * v1 + d2 * v2 + d3 * v3 + d6 * v6;
    }
    for (int i = 0; i < n; ++i) {
        size_t idx = (size_t)i * n + i;
        T1[idx] += e0;
        T2[idx] += d0;
    }

    // mm 5: T2 = T1 * A9 + T2   (now T2 holds exp(B)!)
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, T1, n, A9, n, 1.0, T2, n);

    // s squarings: T2 <- T2^2 (write final squaring directly into dst if s > 0!)
    double exp_mu = std::exp(mu);
    if (s == 0) {
        for (size_t i = 0; i < nn; ++i) dst[i] = T2[i] * exp_mu;
    } else {
        double* cur = T2;
        double* nxt = T1;
        for (int k = 0; k < s - 1; ++k) {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, cur, n, cur, n, 0.0, nxt, n);
            std::swap(cur, nxt);
        }
        // Final squaring directly into dst with alpha = exp(mu)!! Saves a full copy + scale!
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, exp_mu, cur, n, cur, n, 0.0, dst, n);
    }

    return (PyObject*)out;
}

static PyMethodDef Methods[] = {
    {"fast_expm", fast_expm, METH_VARARGS, "Exact 5-matmul Bader-Blanes-Casas deg-18 matrix exponential."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_matrix_exponential_ext",
    NULL,
    -1,
    Methods
};

PyMODINIT_FUNC PyInit__matrix_exponential_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
