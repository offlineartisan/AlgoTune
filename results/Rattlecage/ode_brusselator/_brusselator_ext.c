#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>

static inline void rhs(double X, double Y, double A, double B, double Bp1, double *dX, double *dY) {
    double x2y = X * X * Y;
    *dX = A + x2y - Bp1 * X;
    *dY = B * X - x2y;
}

/* Dormand-Prince 5(4) (RK45) adaptive ODE solver for Brusselator */
static PyObject *solve_brusselator(PyObject *self, PyObject *args) {
    double t0, t1, x0, y0, A, B;
    if (!PyArg_ParseTuple(args, "dddddd", &t0, &t1, &x0, &y0, &A, &B)) {
        return NULL;
    }

    if (t0 == t1) {
        PyObject *out = PyList_New(2);
        PyList_SET_ITEM(out, 0, PyFloat_FromDouble(x0));
        PyList_SET_ITEM(out, 1, PyFloat_FromDouble(y0));
        return out;
    }

    const double Bp1 = B + 1.0;
    const double rtol = 5e-8;
    const double atol = 1e-9;
    const double direction = (t1 >= t0) ? 1.0 : -1.0;

    /* Dormand-Prince 5(4) Butcher tableau */
    const double a21 = 1.0 / 5.0;
    const double a31 = 3.0 / 40.0, a32 = 9.0 / 40.0;
    const double a41 = 44.0 / 45.0, a42 = -56.0 / 15.0, a43 = 32.0 / 9.0;
    const double a51 = 19372.0 / 6561.0, a52 = -25360.0 / 2187.0, a53 = 64448.0 / 6561.0, a54 = -212.0 / 729.0;
    const double a61 = 9017.0 / 3168.0, a62 = -355.0 / 33.0, a63 = 46732.0 / 5247.0, a64 = 49.0 / 176.0, a65 = -5103.0 / 18656.0;

    const double b1 = 35.0 / 384.0, b3 = 500.0 / 1113.0, b4 = 125.0 / 192.0, b5 = -2187.0 / 6784.0, b6 = 11.0 / 84.0;
    const double e1 = 71.0 / 57600.0, e3 = -71.0 / 16695.0, e4 = 71.0 / 1920.0, e5 = -17253.0 / 339200.0, e6 = 22.0 / 525.0, e7 = -1.0 / 40.0;

    double t = t0;
    double X = x0, Y = y0;
    double k1x, k1y;
    rhs(X, Y, A, B, Bp1, &k1x, &k1y);

    /* Initial step size estimate */
    double sx0 = atol + rtol * fabs(X);
    double sy0 = atol + rtol * fabs(Y);
    double d0 = sqrt(0.5 * ((X / sx0) * (X / sx0) + (Y / sy0) * (Y / sy0)));
    double d1 = sqrt(0.5 * ((k1x / sx0) * (k1x / sx0) + (k1y / sy0) * (k1y / sy0)));
    double h = (d0 < 1e-5 || d1 < 1e-5) ? 1e-6 : 0.01 * d0 / d1;
    double max_h = fabs(t1 - t0);
    if (h > max_h) h = max_h;
    h *= direction;

    while (direction * (t1 - t) > 0.0) {
        if (direction * (t + h - t1) > 0.0) {
            h = t1 - t;
        }
        if (fabs(h) < 1e-15 * fabs(t)) break;

        double k2x, k2y, k3x, k3y, k4x, k4y, k5x, k5y, k6x, k6y, k7x, k7y;
        rhs(X + h * a21 * k1x, Y + h * a21 * k1y, A, B, Bp1, &k2x, &k2y);
        rhs(X + h * (a31 * k1x + a32 * k2x), Y + h * (a31 * k1y + a32 * k2y), A, B, Bp1, &k3x, &k3y);
        rhs(X + h * (a41 * k1x + a42 * k2x + a43 * k3x), Y + h * (a41 * k1y + a42 * k2y + a43 * k3y), A, B, Bp1, &k4x, &k4y);
        rhs(X + h * (a51 * k1x + a52 * k2x + a53 * k3x + a54 * k4x), Y + h * (a51 * k1y + a52 * k2y + a53 * k3y + a54 * k4y), A, B, Bp1, &k5x, &k5y);
        rhs(X + h * (a61 * k1x + a62 * k2x + a63 * k3x + a64 * k4x + a65 * k5x),
            Y + h * (a61 * k1y + a62 * k2y + a63 * k3y + a64 * k4y + a65 * k5y), A, B, Bp1, &k6x, &k6y);

        double Xn = X + h * (b1 * k1x + b3 * k3x + b4 * k4x + b5 * k5x + b6 * k6x);
        double Yn = Y + h * (b1 * k1y + b3 * k3y + b4 * k4y + b5 * k5y + b6 * k6y);
        rhs(Xn, Yn, A, B, Bp1, &k7x, &k7y);

        double errX = h * (e1 * k1x + e3 * k3x + e4 * k4x + e5 * k5x + e6 * k6x + e7 * k7x);
        double errY = h * (e1 * k1y + e3 * k3y + e4 * k4y + e5 * k5y + e6 * k6y + e7 * k7y);

        double scX = atol + rtol * (fabs(X) > fabs(Xn) ? fabs(X) : fabs(Xn));
        double scY = atol + rtol * (fabs(Y) > fabs(Yn) ? fabs(Y) : fabs(Yn));
        double err = sqrt(0.5 * ((errX / scX) * (errX / scX) + (errY / scY) * (errY / scY)));

        if (err <= 1.0) {
            t += h;
            X = Xn;
            Y = Yn;
            k1x = k7x;
            k1y = k7y;
            double fac = (err == 0.0) ? 10.0 : 0.9 * pow(err, -0.2);
            if (fac > 10.0) fac = 10.0;
            if (fac < 0.2) fac = 0.2;
            h *= fac;
        } else {
            double fac = 0.9 * pow(err, -0.2);
            if (fac < 0.2) fac = 0.2;
            if (fac > 0.9) fac = 0.9;
            h *= fac;
        }
    }

    PyObject *out = PyList_New(2);
    if (!out) return NULL;
    PyList_SET_ITEM(out, 0, PyFloat_FromDouble(X));
    PyList_SET_ITEM(out, 1, PyFloat_FromDouble(Y));
    return out;
}

static PyMethodDef methods[] = {
    {"solve_brusselator", solve_brusselator, METH_VARARGS, "Fast C RK45 Brusselator ODE solver"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_brusselator_ext",
    NULL,
    -1,
    methods
};

PyMODINIT_FUNC PyInit__brusselator_ext(void) {
    return PyModule_Create(&moduledef);
}
