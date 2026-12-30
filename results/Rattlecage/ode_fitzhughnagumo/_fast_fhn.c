#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>

static inline void fhn_rhs(double v, double w, double a, double b, double c, double I,
                           double *dv, double *dw) {
    *dv = v - (v * v * v) * (1.0 / 3.0) - w + I;
    *dw = a * (b * v - c * w);
}

static PyObject *solve_fhn(PyObject *self, PyObject *args) {
    double t0, t1, v, w, a, b, c, I;
    if (!PyArg_ParseTuple(args, "dddddddd", &t0, &t1, &v, &w, &a, &b, &c, &I)) {
        return NULL;
    }

    if (t1 == t0) {
        PyObject *res = PyList_New(2);
        PyList_SET_ITEM(res, 0, PyFloat_FromDouble(v));
        PyList_SET_ITEM(res, 1, PyFloat_FromDouble(w));
        return res;
    }

    const double rtol = 1e-8;
    const double atol = 1e-8;
    const double safety = 0.9;
    const double min_factor = 0.2;
    const double max_factor = 10.0;
    const double direction = (t1 >= t0) ? 1.0 : -1.0;

    // Dormand-Prince 5(4) coefficients (identical to scipy RK45)
    const double a21 = 1.0 / 5.0;
    const double a31 = 3.0 / 40.0,       a32 = 9.0 / 40.0;
    const double a41 = 44.0 / 45.0,      a42 = -56.0 / 15.0,      a43 = 32.0 / 9.0;
    const double a51 = 19372.0 / 6561.0, a52 = -25360.0 / 2187.0, a53 = 64448.0 / 6561.0, a54 = -212.0 / 729.0;
    const double a61 = 9017.0 / 3168.0,  a62 = -355.0 / 33.0,     a63 = 46732.0 / 5247.0, a64 = 49.0 / 176.0, a65 = -5103.0 / 18656.0;
    const double b1  = 35.0 / 384.0,     b3  = 500.0 / 1113.0,    b4  = 125.0 / 192.0,    b5  = -2187.0 / 6784.0, b6 = 11.0 / 84.0;
    const double e1  = -71.0 / 57600.0,  e3  = 71.0 / 16695.0,    e4  = -71.0 / 1920.0,   e5  = 17253.0 / 339200.0, e6 = -22.0 / 525.0, e7 = 1.0 / 40.0;

    double t = t0;
    double k1v, k1w;
    fhn_rhs(v, w, a, b, c, I, &k1v, &k1w);

    // Initial step size heuristic (Hairer)
    double sc0 = atol + fabs(v) * rtol;
    double sc1 = atol + fabs(w) * rtol;
    double d0 = sqrt(0.5 * ((v / sc0) * (v / sc0) + (w / sc1) * (w / sc1)));
    double d1 = sqrt(0.5 * ((k1v / sc0) * (k1v / sc0) + (k1w / sc1) * (k1w / sc1)));
    double h = (d0 < 1e-5 || d1 < 1e-5) ? 1e-6 : 0.01 * (d0 / d1);
    double rem_init = fabs(t1 - t0);
    if (h > rem_init) h = rem_init;

    while (direction * (t1 - t) > 0.0) {
        double rem = fabs(t1 - t);
        if (h > rem) h = rem;
        double h_signed = direction * h;

        double k2v, k2w, k3v, k3w, k4v, k4w, k5v, k5w, k6v, k6w, k7v, k7w;
        double vn, wn;

        while (1) {
            fhn_rhs(v + h_signed * (a21 * k1v),
                    w + h_signed * (a21 * k1w), a, b, c, I, &k2v, &k2w);

            fhn_rhs(v + h_signed * (a31 * k1v + a32 * k2v),
                    w + h_signed * (a31 * k1w + a32 * k2w), a, b, c, I, &k3v, &k3w);

            fhn_rhs(v + h_signed * (a41 * k1v + a42 * k2v + a43 * k3v),
                    w + h_signed * (a41 * k1w + a42 * k2w + a43 * k3w), a, b, c, I, &k4v, &k4w);

            fhn_rhs(v + h_signed * (a51 * k1v + a52 * k2v + a53 * k3v + a54 * k4v),
                    w + h_signed * (a51 * k1w + a52 * k2w + a53 * k3w + a54 * k4w), a, b, c, I, &k5v, &k5w);

            fhn_rhs(v + h_signed * (a61 * k1v + a62 * k2v + a63 * k3v + a64 * k4v + a65 * k5v),
                    w + h_signed * (a61 * k1w + a62 * k2w + a63 * k3w + a64 * k4w + a65 * k5w), a, b, c, I, &k6v, &k6w);

            vn = v + h_signed * (b1 * k1v + b3 * k3v + b4 * k4v + b5 * k5v + b6 * k6v);
            wn = w + h_signed * (b1 * k1w + b3 * k3w + b4 * k4w + b5 * k5w + b6 * k6w);

            fhn_rhs(vn, wn, a, b, c, I, &k7v, &k7w);

            double err_v = h_signed * (e1 * k1v + e3 * k3v + e4 * k4v + e5 * k5v + e6 * k6v + e7 * k7v);
            double err_w = h_signed * (e1 * k1w + e3 * k3w + e4 * k4w + e5 * k5w + e6 * k6w + e7 * k7w);

            double sv = atol + fmax(fabs(v), fabs(vn)) * rtol;
            double sw = atol + fmax(fabs(w), fabs(wn)) * rtol;
            double err_norm = sqrt(0.5 * ((err_v / sv) * (err_v / sv) + (err_w / sw) * (err_w / sw)));

            if (err_norm <= 1.0) {
                t += h_signed;
                v = vn;
                w = wn;
                k1v = k7v;
                k1w = k7w;

                double factor = (err_norm == 0.0) ? max_factor : fmin(max_factor, safety * pow(err_norm, -0.2));
                h *= factor;
                break;
            } else {
                double factor = fmax(min_factor, safety * pow(err_norm, -0.2));
                h *= factor;
                h_signed = direction * h;
                if (h <= 1e-15 * fmax(1.0, fabs(t))) {
                    break;
                }
            }
        }
    }

    PyObject *res = PyList_New(2);
    PyList_SET_ITEM(res, 0, PyFloat_FromDouble(v));
    PyList_SET_ITEM(res, 1, PyFloat_FromDouble(w));
    return res;
}

static PyMethodDef Methods[] = {
    {"solve_fhn", solve_fhn, METH_VARARGS, "Fast C DOPRI5 solver for FitzHugh-Nagumo ODE"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_fast_fhn", NULL, -1, Methods
};

PyMODINIT_FUNC PyInit__fast_fhn(void) {
    return PyModule_Create(&moduledef);
}
