#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

static inline void lorenz96_rhs(const double *__restrict__ x, double *__restrict__ dxdt, int N, double F) {
    if (N >= 4) {
        dxdt[0] = (x[1] - x[N - 2]) * x[N - 1] - x[0] + F;
        dxdt[1] = (x[2] - x[N - 1]) * x[0]     - x[1] + F;
        #pragma GCC ivdep
        for (int i = 2; i < N - 1; ++i) {
            dxdt[i] = (x[i + 1] - x[i - 2]) * x[i - 1] - x[i] + F;
        }
        dxdt[N - 1] = (x[0] - x[N - 3]) * x[N - 2] - x[N - 1] + F;
    } else {
        for (int i = 0; i < N; ++i) {
            int ip1 = (i + 1) % N;
            int im1 = (i - 1 + N) % N;
            int im2 = (i - 2 + N) % N;
            dxdt[i] = (x[ip1] - x[im2]) * x[im1] - x[i] + F;
        }
    }
}

static PyObject *py_solve_lorenz96(PyObject *self, PyObject *args) {
    PyObject *y0_obj;
    double t0, t1, F;
    if (!PyArg_ParseTuple(args, "Oddd", &y0_obj, &t0, &t1, &F)) {
        return NULL;
    }

    std::vector<double> y;
    if (PyList_CheckExact(y0_obj)) {
        Py_ssize_t n = PyList_GET_SIZE(y0_obj);
        y.resize((size_t)n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            y[(size_t)i] = PyFloat_AsDouble(PyList_GET_ITEM(y0_obj, i));
        }
    } else {
        PyArrayObject *arr = (PyArrayObject *)PyArray_FROM_OTF(y0_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
        if (!arr) return NULL;
        Py_ssize_t n = PyArray_SIZE(arr);
        const double *p = (const double *)PyArray_DATA(arr);
        y.assign(p, p + n);
        Py_DECREF(arr);
    }

    int N = (int)y.size();
    if (N == 0 || t1 == t0) {
        PyObject *out = PyList_New(N);
        for (int i = 0; i < N; ++i) PyList_SET_ITEM(out, i, PyFloat_FromDouble(y[i]));
        return out;
    }

    // Dormand-Prince RK45 (DOPRI5) coefficients (exact same method as scipy RK45)
    constexpr double a21 = 1.0 / 5.0;
    constexpr double a31 = 3.0 / 40.0, a32 = 9.0 / 40.0;
    constexpr double a41 = 44.0 / 45.0, a42 = -56.0 / 15.0, a43 = 32.0 / 9.0;
    constexpr double a51 = 19372.0 / 6561.0, a52 = -25360.0 / 2187.0, a53 = 64448.0 / 6561.0, a54 = -212.0 / 729.0;
    constexpr double a61 = 9017.0 / 3168.0, a62 = -355.0 / 33.0, a63 = 46732.0 / 5247.0, a64 = 49.0 / 176.0, a65 = -5103.0 / 18656.0;
    constexpr double b1 = 35.0 / 384.0, b3 = 500.0 / 1113.0, b4 = 125.0 / 192.0, b5 = -2187.0 / 6784.0, b6 = 11.0 / 84.0;
    constexpr double e1 = 71.0 / 57600.0, e3 = -71.0 / 16695.0, e4 = 71.0 / 1920.0, e5 = -17253.0 / 339200.0, e6 = 22.0 / 525.0, e7 = -1.0 / 40.0;

    // Exact SciPy RK45 tolerances and Hairer initial step / step-size controller
    const double rtol = 1e-8;
    const double atol = 1e-8;
    const double dir = (t1 > t0) ? 1.0 : -1.0;

    std::vector<double> k1(N), k2(N), k3(N), k4(N), k5(N), k6(N), k7(N), ytmp(N), ynew(N);
    double *__restrict__ yp = y.data();
    double *__restrict__ k1p = k1.data();
    double *__restrict__ k2p = k2.data();
    double *__restrict__ k3p = k3.data();
    double *__restrict__ k4p = k4.data();
    double *__restrict__ k5p = k5.data();
    double *__restrict__ k6p = k6.data();
    double *__restrict__ k7p = k7.data();
    double *__restrict__ tmp = ytmp.data();
    double *__restrict__ ynp = ynew.data();

    lorenz96_rhs(yp, k1p, N, F);

    const double inv_N = 1.0 / (double)N;
    // SciPy select_initial_step (order = 4)
    double d0_sq = 0.0, d1_sq = 0.0;
    for (int i = 0; i < N; ++i) {
        double sc = atol + rtol * std::abs(yp[i]);
        double r0 = yp[i] / sc;
        double r1 = k1p[i] / sc;
        d0_sq += r0 * r0;
        d1_sq += r1 * r1;
    }
    double d0 = std::sqrt(d0_sq * inv_N);
    double d1 = std::sqrt(d1_sq * inv_N);
    double h0 = (d0 < 1e-5 || d1 < 1e-5) ? 1e-6 : 0.01 * (d0 / d1);
    double h0_signed = h0 * dir;
    for (int i = 0; i < N; ++i) tmp[i] = yp[i] + h0_signed * k1p[i];
    lorenz96_rhs(tmp, k2p, N, F);
    double d2_sq = 0.0;
    for (int i = 0; i < N; ++i) {
        double sc = atol + rtol * std::abs(yp[i]);
        double r2 = (k2p[i] - k1p[i]) / sc;
        d2_sq += r2 * r2;
    }
    double d2 = std::sqrt(d2_sq * inv_N) / h0;
    double h1;
    if (d1 <= 1e-15 && d2 <= 1e-15) {
        h1 = std::max(1e-6, h0 * 1e-3);
    } else {
        h1 = std::pow(0.01 / std::max(d1, d2), 0.2);
    }
    double h_abs = std::min(100.0 * h0, h1);
    double t = t0;

    for (int step = 0; step < 100000; ++step) {
        if (dir * (t1 - t) <= 0.0) break;
        bool step_rejected = false;
        while (true) {
            double rem = std::abs(t1 - t);
            if (h_abs > rem) h_abs = rem;
            double h = h_abs * dir;

            // Stage 2
            const double ha21 = h * a21;
            #pragma GCC ivdep
            for (int i = 0; i < N; ++i) tmp[i] = yp[i] + ha21 * k1p[i];
            lorenz96_rhs(tmp, k2p, N, F);

            // Stage 3
            const double ha31 = h * a31, ha32 = h * a32;
            #pragma GCC ivdep
            for (int i = 0; i < N; ++i) tmp[i] = yp[i] + ha31 * k1p[i] + ha32 * k2p[i];
            lorenz96_rhs(tmp, k3p, N, F);

            // Stage 4
            const double ha41 = h * a41, ha42 = h * a42, ha43 = h * a43;
            #pragma GCC ivdep
            for (int i = 0; i < N; ++i) tmp[i] = yp[i] + ha41 * k1p[i] + ha42 * k2p[i] + ha43 * k3p[i];
            lorenz96_rhs(tmp, k4p, N, F);

            // Stage 5
            const double ha51 = h * a51, ha52 = h * a52, ha53 = h * a53, ha54 = h * a54;
            #pragma GCC ivdep
            for (int i = 0; i < N; ++i) tmp[i] = yp[i] + ha51 * k1p[i] + ha52 * k2p[i] + ha53 * k3p[i] + ha54 * k4p[i];
            lorenz96_rhs(tmp, k5p, N, F);

            // Stage 6
            const double ha61 = h * a61, ha62 = h * a62, ha63 = h * a63, ha64 = h * a64, ha65 = h * a65;
            #pragma GCC ivdep
            for (int i = 0; i < N; ++i) tmp[i] = yp[i] + ha61 * k1p[i] + ha62 * k2p[i] + ha63 * k3p[i] + ha64 * k4p[i] + ha65 * k5p[i];
            lorenz96_rhs(tmp, k6p, N, F);

            // 5th-order candidate ynew
            const double hb1 = h * b1, hb3 = h * b3, hb4 = h * b4, hb5 = h * b5, hb6 = h * b6;
            #pragma GCC ivdep
            for (int i = 0; i < N; ++i) ynp[i] = yp[i] + hb1 * k1p[i] + hb3 * k3p[i] + hb4 * k4p[i] + hb5 * k5p[i] + hb6 * k6p[i];

            // Stage 7 (FSAL)
            lorenz96_rhs(ynp, k7p, N, F);

            // Error norm
            const double he1 = h * e1, he3 = h * e3, he4 = h * e4, he5 = h * e5, he6 = h * e6, he7 = h * e7;
            double err_sq = 0.0;
            #pragma GCC ivdep
            for (int i = 0; i < N; ++i) {
                double err = he1 * k1p[i] + he3 * k3p[i] + he4 * k4p[i] + he5 * k5p[i] + he6 * k6p[i] + he7 * k7p[i];
                double sc = atol + rtol * std::max(std::abs(yp[i]), std::abs(ynp[i]));
                double r = err / sc;
                err_sq += r * r;
            }
            double err_norm = std::sqrt(err_sq * inv_N);

            if (err_norm < 1.0) {
                t += h;
                std::swap(yp, ynp);
                std::swap(k1p, k7p);
                double factor = (err_norm == 0.0) ? 10.0 : std::min(10.0, 0.9 * std::pow(err_norm, -0.2));
                if (step_rejected) factor = std::min(1.0, factor);
                h_abs *= factor;
                break;
            } else {
                step_rejected = true;
                double factor = std::max(0.2, 0.9 * std::pow(err_norm, -0.2));
                h_abs *= factor;
            }
        }
    }

    PyObject *out = PyList_New(N);
    if (!out) return NULL;
    for (int i = 0; i < N; ++i) {
        PyList_SET_ITEM(out, i, PyFloat_FromDouble(yp[i]));
    }
    return out;
}

static PyMethodDef methods[] = {
    {"solve_lorenz96", py_solve_lorenz96, METH_VARARGS, "Fast C++ DOPRI5 Lorenz-96 solver"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_lorenz96_fast",
    NULL,
    -1,
    methods
};

PyMODINIT_FUNC PyInit__lorenz96_fast(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
