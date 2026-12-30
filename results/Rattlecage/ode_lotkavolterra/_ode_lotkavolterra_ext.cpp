#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cmath>
#include <algorithm>

static inline void rhs(double x, double y, double a, double b, double d, double g, double& dx, double& dy) {
    double xy = x * y;
    dx = a * x - b * xy;
    dy = d * xy - g * y;
}

static PyObject* solve_lv(PyObject* self, PyObject* args) {
    double t0, t1, x, y, a, b, d, g;
    if (!PyArg_ParseTuple(args, "dddddddd", &t0, &t1, &x, &y, &a, &b, &d, &g)) {
        return NULL;
    }

    if (t0 == t1) {
        PyObject* res = PyList_New(2);
        PyList_SET_ITEM(res, 0, PyFloat_FromDouble(x));
        PyList_SET_ITEM(res, 1, PyFloat_FromDouble(y));
        return res;
    }

    const double dir = (t1 > t0) ? 1.0 : -1.0;
    const double rtol = 1e-8;
    const double atol = 1e-10;

    // Dormand-Prince RK45 coefficients
    const double a21 = 1.0 / 5.0;
    const double a31 = 3.0 / 40.0, a32 = 9.0 / 40.0;
    const double a41 = 44.0 / 45.0, a42 = -56.0 / 15.0, a43 = 32.0 / 9.0;
    const double a51 = 19372.0 / 6561.0, a52 = -25360.0 / 2187.0, a53 = 64448.0 / 6561.0, a54 = -212.0 / 729.0;
    const double a61 = 9017.0 / 3168.0, a62 = -355.0 / 33.0, a63 = 46732.0 / 5247.0, a64 = 49.0 / 176.0, a65 = -5103.0 / 18656.0;
    const double a71 = 35.0 / 384.0, a73 = 500.0 / 1113.0, a74 = 125.0 / 192.0, a75 = -2187.0 / 6784.0, a76 = 11.0 / 84.0;

    const double e1 = 71.0 / 57600.0;
    const double e3 = -71.0 / 16695.0;
    const double e4 = 71.0 / 1920.0;
    const double e5 = -17253.0 / 339200.0;
    const double e6 = 22.0 / 525.0;
    const double e7 = -1.0 / 40.0;

    double t = t0;
    double k1x, k1y;
    rhs(x, y, a, b, d, g, k1x, k1y);

    // Initial step size estimate
    double sc0 = atol + std::abs(x) * rtol;
    double sc1 = atol + std::abs(y) * rtol;
    double d0 = std::sqrt(0.5 * ((x / sc0) * (x / sc0) + (y / sc1) * (y / sc1)));
    double d1 = std::sqrt(0.5 * ((k1x / sc0) * (k1x / sc0) + (k1y / sc1) * (k1y / sc1)));
    double h = (d0 < 1e-5 || d1 < 1e-5) ? 1e-6 : 0.01 * (d0 / d1);
    double rem_total = std::abs(t1 - t0);
    if (h > rem_total) h = rem_total;
    h *= dir;

    while ((dir > 0.0 && t < t1) || (dir < 0.0 && t > t1)) {
        if ((dir > 0.0 && t + h > t1) || (dir < 0.0 && t + h < t1)) {
            h = t1 - t;
        }

        double k2x, k2y, k3x, k3y, k4x, k4y, k5x, k5y, k6x, k6y, k7x, k7y;
        double xn, yn;

        rhs(x + h * a21 * k1x, y + h * a21 * k1y, a, b, d, g, k2x, k2y);
        rhs(x + h * (a31 * k1x + a32 * k2x), y + h * (a31 * k1y + a32 * k2y), a, b, d, g, k3x, k3y);
        rhs(x + h * (a41 * k1x + a42 * k2x + a43 * k3x),
            y + h * (a41 * k1y + a42 * k2y + a43 * k3y), a, b, d, g, k4x, k4y);
        rhs(x + h * (a51 * k1x + a52 * k2x + a53 * k3x + a54 * k4x),
            y + h * (a51 * k1y + a52 * k2y + a53 * k3y + a54 * k4y), a, b, d, g, k5x, k5y);
        rhs(x + h * (a61 * k1x + a62 * k2x + a63 * k3x + a64 * k4x + a65 * k5x),
            y + h * (a61 * k1y + a62 * k2y + a63 * k3y + a64 * k4y + a65 * k5y), a, b, d, g, k6x, k6y);

        xn = x + h * (a71 * k1x + a73 * k3x + a74 * k4x + a75 * k5x + a76 * k6x);
        yn = y + h * (a71 * k1y + a73 * k3y + a74 * k4y + a75 * k5y + a76 * k6y);
        rhs(xn, yn, a, b, d, g, k7x, k7y);

        double errx = h * (e1 * k1x + e3 * k3x + e4 * k4x + e5 * k5x + e6 * k6x + e7 * k7x);
        double erry = h * (e1 * k1y + e3 * k3y + e4 * k4y + e5 * k5y + e6 * k6y + e7 * k7y);

        double sx = atol + std::max(std::abs(x), std::abs(xn)) * rtol;
        double sy = atol + std::max(std::abs(y), std::abs(yn)) * rtol;
        double err_norm = std::sqrt(0.5 * ((errx / sx) * (errx / sx) + (erry / sy) * (erry / sy)));

        if (err_norm <= 1.0) {
            t += h;
            x = xn;
            y = yn;
            k1x = k7x;
            k1y = k7y;
            double factor = (err_norm == 0.0) ? 10.0 : std::min(10.0, std::max(0.2, 0.9 * std::pow(err_norm, -0.2)));
            h *= factor;
        } else {
            double factor = std::max(0.2, 0.9 * std::pow(err_norm, -0.2));
            h *= factor;
        }
    }

    PyObject* res = PyList_New(2);
    PyList_SET_ITEM(res, 0, PyFloat_FromDouble(x));
    PyList_SET_ITEM(res, 1, PyFloat_FromDouble(y));
    return res;
}

static PyMethodDef Methods[] = {
    {"solve_lv", solve_lv, METH_VARARGS, "Fast DOPRI5 Lotka-Volterra solver."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_ode_lotkavolterra_ext",
    NULL,
    -1,
    Methods
};

PyMODINIT_FUNC PyInit__ode_lotkavolterra_ext(void) {
    return PyModule_Create(&moduledef);
}
