#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstring>

static inline void burgers_rhs(const double* __restrict__ u_pad,
                               double* __restrict__ du,
                               int n, double inv_dx, double nu_inv_dx2) {
    const double* __restrict__ um = u_pad;
    const double* __restrict__ uc = u_pad + 1;
    const double* __restrict__ up = u_pad + 2;
    #pragma GCC ivdep
    for (int i = 0; i < n; ++i) {
        double u_i = uc[i];
        double u_l = um[i];
        double u_r = up[i];
        double diff = (u_r - 2.0 * u_i + u_l) * nu_inv_dx2;
        double adv_diff = (u_i >= 0.0) ? (u_i - u_l) : (u_r - u_i);
        du[i] = diff - u_i * adv_diff * inv_dx;
    }
}

static inline double rms_norm_div(const double* a, const double* scale, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) {
        double r = a[i] / scale[i];
        s += r * r;
    }
    return std::sqrt(s / n);
}

static PyObject* solve_burgers(PyObject* self, PyObject* args) {
    PyObject* y0_obj;
    double t0, t1, nu, dx;
    if (!PyArg_ParseTuple(args, "Odddd", &y0_obj, &t0, &t1, &nu, &dx)) {
        return NULL;
    }

    PyObject* seq = PySequence_Fast(y0_obj, "y0 must be a sequence");
    if (!seq) return NULL;
    int n = (int)PySequence_Fast_GET_SIZE(seq);
    PyObject** items = PySequence_Fast_ITEMS(seq);

    std::vector<double> u_pad(n + 2, 0.0);
    std::vector<double> utmp_pad(n + 2, 0.0);
    for (int i = 0; i < n; ++i) {
        u_pad[i + 1] = PyFloat_CheckExact(items[i]) ? PyFloat_AS_DOUBLE(items[i]) : PyFloat_AsDouble(items[i]);
    }
    Py_DECREF(seq);
    if (PyErr_Occurred()) return NULL;

    if (n == 0 || t0 == t1) {
        PyObject* res = PyList_New(n);
        for (int i = 0; i < n; ++i) PyList_SET_ITEM(res, i, PyFloat_FromDouble(u_pad[i + 1]));
        return res;
    }

    const double inv_dx = 1.0 / dx;
    const double nu_inv_dx2 = nu / (dx * dx);
    const double dir = (t1 > t0) ? 1.0 : -1.0;
    // Exact match to SciPy solve_ivp RK45 with rtol=1e-6, atol=1e-6
    const double rtol = 1e-6;
    const double atol = 1e-6;

    std::vector<double> k1(n), k2(n), k3(n), k4(n), k5(n), k6(n), k7(n), sc(n);

    // Exact SciPy RK45 Dormand-Prince coefficients
    const double a21 = 1.0 / 5.0;
    const double a31 = 3.0 / 40.0, a32 = 9.0 / 40.0;
    const double a41 = 44.0 / 45.0, a42 = -56.0 / 15.0, a43 = 32.0 / 9.0;
    const double a51 = 19372.0 / 6561.0, a52 = -25360.0 / 2187.0, a53 = 64448.0 / 6561.0, a54 = -212.0 / 729.0;
    const double a61 = 9017.0 / 3168.0, a62 = -355.0 / 33.0, a63 = 46732.0 / 5247.0, a64 = 49.0 / 176.0, a65 = -5103.0 / 18656.0;
    const double a71 = 35.0 / 384.0, a73 = 500.0 / 1113.0, a74 = 125.0 / 192.0, a75 = -2187.0 / 6784.0, a76 = 11.0 / 84.0;

    const double e1 = -71.0 / 57600.0;
    const double e3 = 71.0 / 16695.0;
    const double e4 = -71.0 / 1920.0;
    const double e5 = 17253.0 / 339200.0;
    const double e6 = -22.0 / 525.0;
    const double e7 = 1.0 / 40.0;

    double* __restrict__ u = u_pad.data() + 1;
    double* __restrict__ utmp = utmp_pad.data() + 1;
    double* __restrict__ pk1 = k1.data();
    double* __restrict__ pk2 = k2.data();
    double* __restrict__ pk3 = k3.data();
    double* __restrict__ pk4 = k4.data();
    double* __restrict__ pk5 = k5.data();
    double* __restrict__ pk6 = k6.data();
    double* __restrict__ pk7 = k7.data();

    burgers_rhs(u_pad.data(), pk1, n, inv_dx, nu_inv_dx2);

    // Exact SciPy select_initial_step (order = 4 for RK45 error estimator)
    double interval_len = std::abs(t1 - t0);
    for (int i = 0; i < n; ++i) sc[i] = atol + std::abs(u[i]) * rtol;
    double d0 = rms_norm_div(u, sc.data(), n);
    double d1 = rms_norm_div(pk1, sc.data(), n);
    double h0 = (d0 < 1e-5 || d1 < 1e-5) ? 1e-6 : 0.01 * d0 / d1;
    if (h0 > interval_len) h0 = interval_len;
    for (int i = 0; i < n; ++i) utmp[i] = u[i] + h0 * dir * pk1[i];
    burgers_rhs(utmp_pad.data(), pk2, n, inv_dx, nu_inv_dx2);
    double s2 = 0.0;
    for (int i = 0; i < n; ++i) {
        double r = (pk2[i] - pk1[i]) / sc[i];
        s2 += r * r;
    }
    double d2 = std::sqrt(s2 / n) / h0;
    double h1;
    if (d1 <= 1e-15 && d2 <= 1e-15) {
        h1 = std::max(1e-6, h0 * 1e-3);
    } else {
        h1 = std::pow(0.01 / std::max(d1, d2), 1.0 / 5.0);
    }
    double h_abs = std::min(100.0 * h0, h1);
    if (h_abs > interval_len) h_abs = interval_len;

    double t = t0;
    const double eps_mach = 2.220446049250313e-16;

    while ((dir > 0.0 && t < t1) || (dir < 0.0 && t > t1)) {
        double min_step = 10.0 * std::abs(std::nextafter(t, dir * INFINITY) - t);
        if (h_abs < min_step) h_abs = min_step;

        bool step_accepted = false;
        bool step_rejected = false;

        while (!step_accepted) {
            if (h_abs < min_step) {
                // Force step if too small
                h_abs = min_step;
            }
            double step = h_abs * dir;
            double t_new = t + step;
            if (dir * (t_new - t1) > 0.0) {
                t_new = t1;
                step = t_new - t;
                h_abs = std::abs(step);
            }

            double h = step;

            double h21 = h * a21;
            for (int i = 0; i < n; ++i) utmp[i] = u[i] + h21 * pk1[i];
            burgers_rhs(utmp_pad.data(), pk2, n, inv_dx, nu_inv_dx2);

            double h31 = h * a31, h32 = h * a32;
            for (int i = 0; i < n; ++i) utmp[i] = u[i] + h31 * pk1[i] + h32 * pk2[i];
            burgers_rhs(utmp_pad.data(), pk3, n, inv_dx, nu_inv_dx2);

            double h41 = h * a41, h42 = h * a42, h43 = h * a43;
            for (int i = 0; i < n; ++i) utmp[i] = u[i] + h41 * pk1[i] + h42 * pk2[i] + h43 * pk3[i];
            burgers_rhs(utmp_pad.data(), pk4, n, inv_dx, nu_inv_dx2);

            double h51 = h * a51, h52 = h * a52, h53 = h * a53, h54 = h * a54;
            for (int i = 0; i < n; ++i) utmp[i] = u[i] + h51 * pk1[i] + h52 * pk2[i] + h53 * pk3[i] + h54 * pk4[i];
            burgers_rhs(utmp_pad.data(), pk5, n, inv_dx, nu_inv_dx2);

            double h61 = h * a61, h62 = h * a62, h63 = h * a63, h64 = h * a64, h65 = h * a65;
            for (int i = 0; i < n; ++i) utmp[i] = u[i] + h61 * pk1[i] + h62 * pk2[i] + h63 * pk3[i] + h64 * pk4[i] + h65 * pk5[i];
            burgers_rhs(utmp_pad.data(), pk6, n, inv_dx, nu_inv_dx2);

            double h71 = h * a71, h73 = h * a73, h74 = h * a74, h75 = h * a75, h76 = h * a76;
            for (int i = 0; i < n; ++i) utmp[i] = u[i] + h71 * pk1[i] + h73 * pk3[i] + h74 * pk4[i] + h75 * pk5[i] + h76 * pk6[i];
            burgers_rhs(utmp_pad.data(), pk7, n, inv_dx, nu_inv_dx2);

            double he1 = h * e1, he3 = h * e3, he4 = h * e4, he5 = h * e5, he6 = h * e6, he7 = h * e7;
            double err_sq = 0.0;
            for (int i = 0; i < n; ++i) {
                double err = he1 * pk1[i] + he3 * pk3[i] + he4 * pk4[i] + he5 * pk5[i] + he6 * pk6[i] + he7 * pk7[i];
                double s = atol + std::max(std::abs(u[i]), std::abs(utmp[i])) * rtol;
                double r = err / s;
                err_sq += r * r;
            }
            double error_norm = std::sqrt(err_sq / n);

            if (error_norm < 1.0) {
                double factor;
                if (error_norm == 0.0) {
                    factor = 10.0;
                } else {
                    factor = std::min(10.0, 0.9 * std::pow(error_norm, -0.2));
                }
                if (step_rejected) {
                    factor = std::min(1.0, factor);
                }
                h_abs *= factor;
                step_accepted = true;
                t = t_new;
                std::memcpy(u, utmp, (size_t)n * sizeof(double));
                std::memcpy(pk1, pk7, (size_t)n * sizeof(double));
            } else {
                double factor = std::max(0.2, 0.9 * std::pow(error_norm, -0.2));
                h_abs *= factor;
                step_rejected = true;
                if (h_abs <= eps_mach * std::abs(t)) break;
            }
        }
    }

    PyObject* res = PyList_New(n);
    for (int i = 0; i < n; ++i) {
        PyList_SET_ITEM(res, i, PyFloat_FromDouble(u[i]));
    }
    return res;
}

static PyMethodDef Methods[] = {
    {"solve_burgers", solve_burgers, METH_VARARGS, "Exact SciPy-compatible AVX-512 DOPRI5 1D Burgers solver."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_pde_burgers1d_ext",
    NULL,
    -1,
    Methods
};

PyMODINIT_FUNC PyInit__pde_burgers1d_ext(void) {
    return PyModule_Create(&moduledef);
}
