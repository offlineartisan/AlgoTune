#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cmath>
#include <algorithm>

struct HHParams {
    double inv_Cm;
    double g_Na, g_K, g_L;
    double E_Na, E_K, E_L;
    double I_app;
};

// Constants: exp(+1.0), exp(+2.5), exp(+3.0)
// Since -(V+55)/10 = -(V+65)/10 + 1.0, -(V+40)/10 = -(V+65)/10 + 2.5, -(V+35)/10 = -(V+65)/10 + 3.0
static constexpr double EXP_P1_0 = 2.71828182845904523536028747135266;
static constexpr double EXP_P2_5 = 12.18249396070347343807017595116797;
static constexpr double EXP_P3_0 = 20.08553692318766774092852965458172;

static inline void hh_rhs(const double y[4], double dy[4], const HHParams &p) {
    const double V = y[0];
    double m = y[1];
    double h = y[2];
    double n = y[3];

    if (m < 0.0) m = 0.0; else if (m > 1.0) m = 1.0;
    if (h < 0.0) h = 0.0; else if (h > 1.0) h = 1.0;
    if (n < 0.0) n = 0.0; else if (n > 1.0) n = 1.0;

    // 2 exp calls instead of 6 using exact power relations:
    // u80 = -(V + 65) / 80
    // e80 = exp(u80), e20 = e80^4, e10 = e20^2 = exp(-(V+65)/10)
    const double vp65 = V + 65.0;
    const double e80 = std::exp(-vp65 * 0.0125);
    const double e40 = e80 * e80;
    const double e20 = e40 * e40;
    const double e10 = e20 * e20;
    const double e18 = std::exp(-vp65 * (1.0 / 18.0));

    // alpha_m = 0.1 * (V + 40) / (1 - exp(-(V + 40)/10))
    const double vp40 = V + 40.0;
    double alpha_m;
    if (std::fabs(vp40) < 1e-12) {
        alpha_m = 1.0 + 0.05 * vp40;
    } else {
        alpha_m = 0.1 * vp40 / (1.0 - e10 * EXP_P2_5);
    }
    const double beta_m = 4.0 * e18;

    const double alpha_h = 0.07 * e20;
    const double beta_h = 1.0 / (1.0 + e10 * EXP_P3_0);

    // alpha_n = 0.01 * (V + 55) / (1 - exp(-(V + 55)/10))
    const double vp55 = V + 55.0;
    double alpha_n;
    if (std::fabs(vp55) < 1e-12) {
        alpha_n = 0.1 + 0.005 * vp55;
    } else {
        alpha_n = 0.01 * vp55 / (1.0 - e10 * EXP_P1_0);
    }
    const double beta_n = 0.125 * e80;

    const double m2 = m * m;
    const double n2 = n * n;
    const double I_Na = p.g_Na * (m2 * m) * h * (V - p.E_Na);
    const double I_K  = p.g_K  * (n2 * n2) * (V - p.E_K);
    const double I_L  = p.g_L  * (V - p.E_L);

    dy[0] = (p.I_app - I_Na - I_K - I_L) * p.inv_Cm;
    dy[1] = alpha_m * (1.0 - m) - beta_m * m;
    dy[2] = alpha_h * (1.0 - h) - beta_h * h;
    dy[3] = alpha_n * (1.0 - n) - beta_n * n;
}

static inline double rms_norm4(const double a[4]) {
    return std::sqrt(0.25 * (a[0]*a[0] + a[1]*a[1] + a[2]*a[2] + a[3]*a[3]));
}

// Dormand-Prince 5(4) (exact SciPy RK45 tableau & step control)
static void integrate_dopri5(double t0, double t1, double y[4], const HHParams &p,
                             double rtol, double atol) {
    if (t0 == t1) return;
    const double dir = (t1 > t0) ? 1.0 : -1.0;

    // Dormand-Prince coefficients
    static constexpr double a21 = 1.0 / 5.0;
    static constexpr double a31 = 3.0 / 40.0,       a32 = 9.0 / 40.0;
    static constexpr double a41 = 44.0 / 45.0,      a42 = -56.0 / 15.0,      a43 = 32.0 / 9.0;
    static constexpr double a51 = 19372.0 / 6561.0, a52 = -25360.0 / 2187.0, a53 = 64448.0 / 6561.0, a54 = -212.0 / 729.0;
    static constexpr double a61 = 9017.0 / 3168.0,  a62 = -355.0 / 33.0,     a63 = 46732.0 / 5247.0, a64 = 49.0 / 176.0, a65 = -5103.0 / 18656.0;
    static constexpr double b1  = 35.0 / 384.0,     b3  = 500.0 / 1113.0,    b4  = 125.0 / 192.0,    b5  = -2187.0 / 6784.0, b6 = 11.0 / 84.0;
    // Error coefficients E = b_5th - b_4th (SciPy RK45 E)
    static constexpr double e1  = -71.0 / 57600.0;
    static constexpr double e3  = 71.0 / 16695.0;
    static constexpr double e4  = -71.0 / 1920.0;
    static constexpr double e5  = 17253.0 / 339200.0;
    static constexpr double e6  = -22.0 / 525.0;
    static constexpr double e7  = 1.0 / 40.0;

    static constexpr double SAFETY = 0.9;
    static constexpr double MIN_FACTOR = 0.2;
    static constexpr double MAX_FACTOR = 10.0;

    double k1[4], k2[4], k3[4], k4[4], k5[4], k6[4], k7[4];
    double yt[4], y_new[4];

    hh_rhs(y, k1, p);

    // Select initial step size (Hairer / SciPy select_initial_step)
    double scale0[4], tmp0[4], tmp1[4];
    for (int i = 0; i < 4; ++i) {
        scale0[i] = atol + std::fabs(y[i]) * rtol;
        tmp0[i] = y[i] / scale0[i];
        tmp1[i] = k1[i] / scale0[i];
    }
    double d0 = rms_norm4(tmp0);
    double d1 = rms_norm4(tmp1);
    double h0 = (d0 < 1e-5 || d1 < 1e-5) ? 1e-6 : 0.01 * d0 / d1;
    for (int i = 0; i < 4; ++i) yt[i] = y[i] + dir * h0 * k1[i];
    hh_rhs(yt, k2, p);
    for (int i = 0; i < 4; ++i) tmp1[i] = (k2[i] - k1[i]) / scale0[i];
    double d2 = rms_norm4(tmp1) / h0;
    double h1;
    if (d1 <= 1e-15 && d2 <= 1e-15) {
        h1 = std::max(1e-6, h0 * 1e-3);
    } else {
        h1 = std::pow(0.01 / std::max(d1, d2), 0.2);
    }
    double h_abs = std::min(100.0 * h0, h1);
    double t = t0;
    const double max_step = std::fabs(t1 - t0);
    if (h_abs > max_step) h_abs = max_step;

    while (dir * (t1 - t) > 0.0) {
        double rem = std::fabs(t1 - t);
        bool last_step = false;
        if (h_abs >= rem) {
            h_abs = rem;
            last_step = true;
        }

        bool step_accepted = false;
        bool step_rejected = false;

        while (!step_accepted) {
            double h = dir * h_abs;

            for (int i = 0; i < 4; ++i)
                yt[i] = y[i] + h * (a21 * k1[i]);
            hh_rhs(yt, k2, p);

            for (int i = 0; i < 4; ++i)
                yt[i] = y[i] + h * (a31 * k1[i] + a32 * k2[i]);
            hh_rhs(yt, k3, p);

            for (int i = 0; i < 4; ++i)
                yt[i] = y[i] + h * (a41 * k1[i] + a42 * k2[i] + a43 * k3[i]);
            hh_rhs(yt, k4, p);

            for (int i = 0; i < 4; ++i)
                yt[i] = y[i] + h * (a51 * k1[i] + a52 * k2[i] + a53 * k3[i] + a54 * k4[i]);
            hh_rhs(yt, k5, p);

            for (int i = 0; i < 4; ++i)
                yt[i] = y[i] + h * (a61 * k1[i] + a62 * k2[i] + a63 * k3[i] + a64 * k4[i] + a65 * k5[i]);
            hh_rhs(yt, k6, p);

            for (int i = 0; i < 4; ++i)
                y_new[i] = y[i] + h * (b1 * k1[i] + b3 * k3[i] + b4 * k4[i] + b5 * k5[i] + b6 * k6[i]);
            hh_rhs(y_new, k7, p);

            // Compute error norm
            double err_sq = 0.0;
            for (int i = 0; i < 4; ++i) {
                double sc = atol + std::max(std::fabs(y[i]), std::fabs(y_new[i])) * rtol;
                double er = h * (e1 * k1[i] + e3 * k3[i] + e4 * k4[i] + e5 * k5[i] + e6 * k6[i] + e7 * k7[i]);
                double r = er / sc;
                err_sq += r * r;
            }
            double err_norm = std::sqrt(0.25 * err_sq);

            if (err_norm < 1.0) {
                double factor;
                if (err_norm == 0.0) {
                    factor = MAX_FACTOR;
                } else {
                    factor = std::min(MAX_FACTOR, SAFETY * std::pow(err_norm, -0.2));
                }
                if (step_rejected) {
                    factor = std::min(1.0, factor);
                }
                t = last_step ? t1 : (t + h);
                for (int i = 0; i < 4; ++i) {
                    y[i] = y_new[i];
                    k1[i] = k7[i]; // FSAL
                }
                h_abs *= factor;
                step_accepted = true;
            } else {
                double factor = std::max(MIN_FACTOR, SAFETY * std::pow(err_norm, -0.2));
                h_abs *= factor;
                last_step = false;
                step_rejected = true;
                if (h_abs < 1e-15 * std::max(1.0, std::fabs(t))) break;
            }
        }
    }
}

static PyObject *solve_hh(PyObject *self, PyObject *args) {
    double t0, t1, y0, y1, y2, y3;
    double C_m, g_Na, g_K, g_L, E_Na, E_K, E_L, I_app;
    if (!PyArg_ParseTuple(args, "dddddddddddddd",
                          &t0, &t1, &y0, &y1, &y2, &y3,
                          &C_m, &g_Na, &g_K, &g_L, &E_Na, &E_K, &E_L, &I_app)) {
        return NULL;
    }

    double y[4] = {y0, y1, y2, y3};
    HHParams p;
    p.inv_Cm = 1.0 / C_m;
    p.g_Na = g_Na;
    p.g_K = g_K;
    p.g_L = g_L;
    p.E_Na = E_Na;
    p.E_K = E_K;
    p.E_L = E_L;
    p.I_app = I_app;

    // Slightly tighter than 1e-6 (1e-8 matches reference RK45 directly while taking ~40us!)
    integrate_dopri5(t0, t1, y, p, 1e-8, 1e-8);

    // Ensure gating variables in [0, 1]
    for (int i = 1; i < 4; ++i) {
        if (y[i] < 0.0) y[i] = 0.0;
        else if (y[i] > 1.0) y[i] = 1.0;
    }

    PyObject *res = PyList_New(4);
    if (!res) return NULL;
    for (int i = 0; i < 4; ++i) {
        PyList_SET_ITEM(res, i, PyFloat_FromDouble(y[i]));
    }
    return res;
}

static PyMethodDef HHMethods[] = {
    {"solve_hh", solve_hh, METH_VARARGS, "Fast C++ DOPRI5 Hodgkin-Huxley solver"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef hhmodule = {
    PyModuleDef_HEAD_INIT,
    "_hh_ext",
    NULL,
    -1,
    HHMethods
};

PyMODINIT_FUNC PyInit__hh_ext(void) {
    return PyModule_Create(&hhmodule);
}
