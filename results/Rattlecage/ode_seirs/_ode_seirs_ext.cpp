#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cmath>
#include <algorithm>

static inline void rhs(
    double S, double E, double I, double R,
    double beta, double sigma, double gamma, double omega,
    double& dS, double& dE, double& dI, double& dR
) {
    double bSI = beta * S * I;
    double sE = sigma * E;
    double gI = gamma * I;
    double oR = omega * R;
    dS = -bSI + oR;
    dE = bSI - sE;
    dI = sE - gI;
    dR = gI - oR;
}

static PyObject* solve_seirs(PyObject* self, PyObject* args) {
    double t0, t1, S, E, I, R, beta, sigma, gamma, omega;
    if (!PyArg_ParseTuple(args, "dddddddddd", &t0, &t1, &S, &E, &I, &R, &beta, &sigma, &gamma, &omega)) {
        return nullptr;
    }

    if (t1 == t0) {
        PyObject* out = PyList_New(4);
        PyList_SET_ITEM(out, 0, PyFloat_FromDouble(S));
        PyList_SET_ITEM(out, 1, PyFloat_FromDouble(E));
        PyList_SET_ITEM(out, 2, PyFloat_FromDouble(I));
        PyList_SET_ITEM(out, 3, PyFloat_FromDouble(R));
        return out;
    }

    const double dir = (t1 > t0) ? 1.0 : -1.0;
    const double rtol = 1e-8;
    const double atol = 1e-11;

    // Dormand-Prince RK45 coefficients
    constexpr double a21 = 1.0 / 5.0;
    constexpr double a31 = 3.0 / 40.0,       a32 = 9.0 / 40.0;
    constexpr double a41 = 44.0 / 45.0,      a42 = -56.0 / 15.0,     a43 = 32.0 / 9.0;
    constexpr double a51 = 19372.0 / 6561.0, a52 = -25360.0 / 2187.0, a53 = 64448.0 / 6561.0, a54 = -212.0 / 729.0;
    constexpr double a61 = 9017.0 / 3168.0,  a62 = -355.0 / 33.0,    a63 = 46732.0 / 5247.0, a64 = 49.0 / 176.0, a65 = -5103.0 / 18656.0;
    constexpr double b1 = 35.0 / 384.0,      b3 = 500.0 / 1113.0,    b4 = 125.0 / 192.0,     b5 = -2187.0 / 6784.0, b6 = 11.0 / 84.0;
    // Error coefficients (b_i - b*_i)
    constexpr double e1 = 71.0 / 57600.0;
    constexpr double e3 = -71.0 / 16695.0;
    constexpr double e4 = 71.0 / 1920.0;
    constexpr double e5 = -17253.0 / 339200.0;
    constexpr double e6 = 22.0 / 525.0;
    constexpr double e7 = -1.0 / 40.0;

    double k1S, k1E, k1I, k1R;
    rhs(S, E, I, R, beta, sigma, gamma, omega, k1S, k1E, k1I, k1R);

    // Initial step size estimate
    double scale0 = atol + rtol * std::abs(S);
    double scale1 = atol + rtol * std::abs(E);
    double scale2 = atol + rtol * std::abs(I);
    double scale3 = atol + rtol * std::abs(R);
    double d0 = std::sqrt(0.25 * (
        (S / scale0) * (S / scale0) + (E / scale1) * (E / scale1) +
        (I / scale2) * (I / scale2) + (R / scale3) * (R / scale3)
    ));
    double d1 = std::sqrt(0.25 * (
        (k1S / scale0) * (k1S / scale0) + (k1E / scale1) * (k1E / scale1) +
        (k1I / scale2) * (k1I / scale2) + (k1R / scale3) * (k1R / scale3)
    ));
    double h = (d0 < 1e-5 || d1 < 1e-5) ? 1e-6 : 0.01 * (d0 / d1);
    double rem = std::abs(t1 - t0);
    if (h > rem) h = rem;

    double t = t0;
    int steps = 0;
    while (dir * (t1 - t) > 0.0 && steps < 2000000) {
        ++steps;
        double dist = std::abs(t1 - t);
        if (h > dist) h = dist;
        double hs = dir * h;

        double y2S = S + hs * a21 * k1S;
        double y2E = E + hs * a21 * k1E;
        double y2I = I + hs * a21 * k1I;
        double y2R = R + hs * a21 * k1R;
        double k2S, k2E, k2I, k2R;
        rhs(y2S, y2E, y2I, y2R, beta, sigma, gamma, omega, k2S, k2E, k2I, k2R);

        double y3S = S + hs * (a31 * k1S + a32 * k2S);
        double y3E = E + hs * (a31 * k1E + a32 * k2E);
        double y3I = I + hs * (a31 * k1I + a32 * k2I);
        double y3R = R + hs * (a31 * k1R + a32 * k2R);
        double k3S, k3E, k3I, k3R;
        rhs(y3S, y3E, y3I, y3R, beta, sigma, gamma, omega, k3S, k3E, k3I, k3R);

        double y4S = S + hs * (a41 * k1S + a42 * k2S + a43 * k3S);
        double y4E = E + hs * (a41 * k1E + a42 * k2E + a43 * k3E);
        double y4I = I + hs * (a41 * k1I + a42 * k2I + a43 * k3I);
        double y4R = R + hs * (a41 * k1R + a42 * k2R + a43 * k3R);
        double k4S, k4E, k4I, k4R;
        rhs(y4S, y4E, y4I, y4R, beta, sigma, gamma, omega, k4S, k4E, k4I, k4R);

        double y5S = S + hs * (a51 * k1S + a52 * k2S + a53 * k3S + a54 * k4S);
        double y5E = E + hs * (a51 * k1E + a52 * k2E + a53 * k3E + a54 * k4E);
        double y5I = I + hs * (a51 * k1I + a52 * k2I + a53 * k3I + a54 * k4I);
        double y5R = R + hs * (a51 * k1R + a52 * k2R + a53 * k3R + a54 * k4R);
        double k5S, k5E, k5I, k5R;
        rhs(y5S, y5E, y5I, y5R, beta, sigma, gamma, omega, k5S, k5E, k5I, k5R);

        double y6S = S + hs * (a61 * k1S + a62 * k2S + a63 * k3S + a64 * k4S + a65 * k5S);
        double y6E = E + hs * (a61 * k1E + a62 * k2E + a63 * k3E + a64 * k4E + a65 * k5E);
        double y6I = I + hs * (a61 * k1I + a62 * k2I + a63 * k3I + a64 * k4I + a65 * k5I);
        double y6R = R + hs * (a61 * k1R + a62 * k2R + a63 * k3R + a64 * k4R + a65 * k5R);
        double k6S, k6E, k6I, k6R;
        rhs(y6S, y6E, y6I, y6R, beta, sigma, gamma, omega, k6S, k6E, k6I, k6R);

        double nS = S + hs * (b1 * k1S + b3 * k3S + b4 * k4S + b5 * k5S + b6 * k6S);
        double nE = E + hs * (b1 * k1E + b3 * k3E + b4 * k4E + b5 * k5E + b6 * k6E);
        double nI = I + hs * (b1 * k1I + b3 * k3I + b4 * k4I + b5 * k5I + b6 * k6I);
        double nR = R + hs * (b1 * k1R + b3 * k3R + b4 * k4R + b5 * k5R + b6 * k6R);

        double k7S, k7E, k7I, k7R;
        rhs(nS, nE, nI, nR, beta, sigma, gamma, omega, k7S, k7E, k7I, k7R);

        double errS = hs * (e1 * k1S + e3 * k3S + e4 * k4S + e5 * k5S + e6 * k6S + e7 * k7S);
        double errE = hs * (e1 * k1E + e3 * k3E + e4 * k4E + e5 * k5E + e6 * k6E + e7 * k7E);
        double errI = hs * (e1 * k1I + e3 * k3I + e4 * k4I + e5 * k5I + e6 * k6I + e7 * k7I);
        double errR = hs * (e1 * k1R + e3 * k3R + e4 * k4R + e5 * k5R + e6 * k6R + e7 * k7R);

        double sS = atol + rtol * std::max(std::abs(S), std::abs(nS));
        double sE = atol + rtol * std::max(std::abs(E), std::abs(nE));
        double sI = atol + rtol * std::max(std::abs(I), std::abs(nI));
        double sR = atol + rtol * std::max(std::abs(R), std::abs(nR));

        double err_norm = std::sqrt(0.25 * (
            (errS / sS) * (errS / sS) + (errE / sE) * (errE / sE) +
            (errI / sI) * (errI / sI) + (errR / sR) * (errR / sR)
        ));

        if (err_norm <= 1.0) {
            t += hs;
            S = nS; E = nE; I = nI; R = nR;
            k1S = k7S; k1E = k7E; k1I = k7I; k1R = k7R;
            if (err_norm == 0.0) {
                h *= 10.0;
            } else {
                double factor = std::min(10.0, std::max(0.2, 0.9 * std::pow(err_norm, -0.2)));
                h *= factor;
            }
        } else {
            double factor = std::max(0.2, 0.9 * std::pow(err_norm, -0.2));
            h *= factor;
            if (h < 1e-15 * std::max(1.0, std::abs(t))) break;
        }
    }

    PyObject* out = PyList_New(4);
    PyList_SET_ITEM(out, 0, PyFloat_FromDouble(S));
    PyList_SET_ITEM(out, 1, PyFloat_FromDouble(E));
    PyList_SET_ITEM(out, 2, PyFloat_FromDouble(I));
    PyList_SET_ITEM(out, 3, PyFloat_FromDouble(R));
    return out;
}

static PyMethodDef methods[] = {
    {"solve_seirs", solve_seirs, METH_VARARGS, "Fast Dormand-Prince RK45 for SEIRS ODE"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_ode_seirs_ext", nullptr, -1, methods
};

PyMODINIT_FUNC PyInit__ode_seirs_ext(void) {
    return PyModule_Create(&moduledef);
}
