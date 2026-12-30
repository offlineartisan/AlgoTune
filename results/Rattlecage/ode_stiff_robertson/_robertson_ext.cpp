#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cmath>
#include <algorithm>
#include <complex>

// Hairer & Wanner RADAU5 (3-stage, order 5, L-stable) specialized for the 3-var Robertson stiff ODE:
// f0 = -k1*y0 + k3*y1*y2
// f1 =  k1*y0 - k2*y1^2 - k3*y1*y2
// f2 =  k2*y1^2

struct LU3Real {
    double a[3][3];
    int p[3];

    bool factor(const double M[3][3]) {
        for (int i = 0; i < 3; ++i) {
            p[i] = i;
            for (int j = 0; j < 3; ++j) a[i][j] = M[i][j];
        }
        for (int k = 0; k < 3; ++k) {
            int piv = k;
            double mx = std::fabs(a[k][k]);
            for (int i = k + 1; i < 3; ++i) {
                double v = std::fabs(a[i][k]);
                if (v > mx) { mx = v; piv = i; }
            }
            if (mx < 1e-300) return false;
            if (piv != k) {
                std::swap(p[k], p[piv]);
                for (int j = 0; j < 3; ++j) std::swap(a[k][j], a[piv][j]);
            }
            double inv = 1.0 / a[k][k];
            for (int i = k + 1; i < 3; ++i) {
                a[i][k] *= inv;
                for (int j = k + 1; j < 3; ++j) {
                    a[i][j] -= a[i][k] * a[k][j];
                }
            }
        }
        return true;
    }

    void solve(const double b[3], double x[3]) const {
        double y[3];
        y[0] = b[p[0]];
        y[1] = b[p[1]] - a[1][0] * y[0];
        y[2] = b[p[2]] - a[2][0] * y[0] - a[2][1] * y[1];
        x[2] = y[2] / a[2][2];
        x[1] = (y[1] - a[1][2] * x[2]) / a[1][1];
        x[0] = (y[0] - a[0][1] * x[1] - a[0][2] * x[2]) / a[0][0];
    }
};

using cpx = std::complex<double>;

struct LU3Cpx {
    cpx a[3][3];
    int p[3];

    bool factor(const cpx M[3][3]) {
        for (int i = 0; i < 3; ++i) {
            p[i] = i;
            for (int j = 0; j < 3; ++j) a[i][j] = M[i][j];
        }
        for (int k = 0; k < 3; ++k) {
            int piv = k;
            double mx = std::norm(a[k][k]);
            for (int i = k + 1; i < 3; ++i) {
                double v = std::norm(a[i][k]);
                if (v > mx) { mx = v; piv = i; }
            }
            if (mx < 1e-300) return false;
            if (piv != k) {
                std::swap(p[k], p[piv]);
                for (int j = 0; j < 3; ++j) std::swap(a[k][j], a[piv][j]);
            }
            cpx inv = cpx(1.0, 0.0) / a[k][k];
            for (int i = k + 1; i < 3; ++i) {
                a[i][k] *= inv;
                for (int j = k + 1; j < 3; ++j) {
                    a[i][j] -= a[i][k] * a[k][j];
                }
            }
        }
        return true;
    }

    void solve(const cpx b[3], cpx x[3]) const {
        cpx y[3];
        y[0] = b[p[0]];
        y[1] = b[p[1]] - a[1][0] * y[0];
        y[2] = b[p[2]] - a[2][0] * y[0] - a[2][1] * y[1];
        x[2] = y[2] / a[2][2];
        x[1] = (y[1] - a[1][2] * x[2]) / a[1][1];
        x[0] = (y[0] - a[0][1] * x[1] - a[0][2] * x[2]) / a[0][0];
    }
};

static inline void rober_rhs(double k1, double k2, double k3, const double y[3], double f[3]) {
    double a = k1 * y[0];
    double b = k2 * y[1] * y[1];
    double c = k3 * y[1] * y[2];
    f[0] = -a + c;
    f[1] =  a - b - c;
    f[2] =  b;
}

static inline void rober_jac(double k1, double k2, double k3, const double y[3], double J[3][3]) {
    double t1 = 2.0 * k2 * y[1];
    double t2 = k3 * y[2];
    double t3 = k3 * y[1];
    J[0][0] = -k1;  J[0][1] = t2;         J[0][2] = t3;
    J[1][0] =  k1;  J[1][1] = -t1 - t2;   J[1][2] = -t3;
    J[2][0] =  0.0; J[2][1] = t1;         J[2][2] = 0.0;
}

// RADAU5 constants (Hairer & Wanner, Solving ODEs II)
static constexpr double S6 = 2.44948974278317809820; // sqrt(6)
// Eigenvalues of A^{-1}
static constexpr double GAMMA = 3.63783425274449573221;
static constexpr double ALPHA = 2.68108287362775213390;
static constexpr double BETA  = 3.05043019924741056943;

// Transformation matrix T (Z = T * W)
static constexpr double T00 =  9.1232394870892942792e-2;
static constexpr double T01 = -1.4125529502095420843e-1;
static constexpr double T02 = -3.0029194105147424492e-2;
static constexpr double T10 =  2.4171793270710701896e-1;
static constexpr double T11 =  2.0412935229379993199e-1;
static constexpr double T12 =  3.8294211275726193779e-1;
static constexpr double T20 =  9.6604818261509293619e-1;
// T21 = 1.0, T22 = 0.0

// Inverse transformation matrix TI = T^{-1} (W = TI * Z)
static constexpr double TI00 =  4.3255798900631553510;
static constexpr double TI01 =  3.3919925181580986954e-1;
static constexpr double TI02 =  5.4177053993587487119e-1;
static constexpr double TI10 = -4.1787185915519047273;
static constexpr double TI11 = -3.2768282076106238708e-1;
static constexpr double TI12 =  4.7662355450055045196e-1;
static constexpr double TI20 = -5.0287263494578687595e-1;
static constexpr double TI21 =  2.5719269498556054292;
static constexpr double TI22 = -5.9603920482822492497e-1;

// Error estimator weights e_i (already divided by gamma? Hairer: err = (I - h*gamma^{-1}*J)^{-1} * (h*f0 + e0*z0 + e1*z1 + e2*z2))
// Wait: in Hairer's radau5.f:
// E1 = (-13 - 7*sqrt(6)) / 3
// E2 = (-13 + 7*sqrt(6)) / 3
// E3 = -1 / 3
// F_err = (E1*Z1 + E2*Z2 + E3*Z3)/h + F0, then solve (GAMMA/h * I - J) * err = F_err!
// Wait: let's verify! In SciPy Radau (which uses Hairer's exact formula):
// E = np.array([-13 - 7*sqrt(6), -13 + 7*sqrt(6), -1]) / 3.0
// (1/(h*gamma) * ... no, SciPy uses MU_REAL = gamma, solves (MU_REAL/h * I - J) * err = f0 + (E[0]*Z0 + E[1]*Z1 + E[2]*Z2)/h)
// Let's check: E1+E2+E3 = (-26 - 1)/3 = -9, wait: at y'=1, Z_i = c_i * h:
// c = [(4-sqrt(6))/10, (4+sqrt(6))/10, 1]
// E1*c1 + E2*c2 + E3*c3 = ((-13-7s6)(4-s6) + (-13+7s6)(4+s6))/30 - 1/3
//   = ((-52+42 + 13s6 - 28s6) + (-52+42 - 13s6 + 28s6))/30 - 1/3 = -20/30 - 1/3 = -1!
// So (E1*Z1 + E2*Z2 + E3*Z3)/h + f0 = -1 + 1 = 0! Exact!
static constexpr double E0 = (-13.0 - 7.0 * S6) / 3.0;
static constexpr double E1 = (-13.0 + 7.0 * S6) / 3.0;
static constexpr double E2 = -1.0 / 3.0;

// Collocation points for extrapolation
static constexpr double C0 = (4.0 - S6) / 10.0;
static constexpr double C1 = (4.0 + S6) / 10.0;
// C2 = 1.0

static bool integrate_robertson(double t0, double t1, const double y0[3],
                                double k1, double k2, double k3,
                                double rtol, double atol, double y_out[3]) {
    double y[3] = {y0[0], y0[1], y0[2]};
    if (t1 == t0) {
        y_out[0] = y[0]; y_out[1] = y[1]; y_out[2] = y[2];
        return true;
    }

    double t = t0;
    double f0[3];
    rober_rhs(k1, k2, k3, y, f0);

    // Initial step size estimate
    double sc0[3];
    for (int i = 0; i < 3; ++i) sc0[i] = atol + rtol * std::fabs(y[i]);
    double d0 = std::sqrt((y[0]/sc0[0])*(y[0]/sc0[0]) + (y[1]/sc0[1])*(y[1]/sc0[1]) + (y[2]/sc0[2])*(y[2]/sc0[2])) / std::sqrt(3.0);
    double d1 = std::sqrt((f0[0]/sc0[0])*(f0[0]/sc0[0]) + (f0[1]/sc0[1])*(f0[1]/sc0[1]) + (f0[2]/sc0[2])*(f0[2]/sc0[2])) / std::sqrt(3.0);
    double h = (d0 < 1e-5 || d1 < 1e-5) ? 1e-6 : 0.01 * d0 / d1;
    h = std::min(h, t1 - t0);
    h = std::max(h, 1e-12);

    double J[3][3];
    LU3Real lu_real;
    LU3Cpx lu_cpx;
    bool have_jac = false;
    bool have_lu = false;
    double h_lu = 0.0;

    // Stage increments Z[s][i] (s=0,1,2; i=0,1,2) and previous step polynomial coeffs for prediction
    double Z[3][3] = {};
    double W[3][3] = {};
    bool first_step = true;
    bool last_rejected = false;
    double h_old = h, err_old = 1.0;

    // Interpolation polynomial coefficients from previous step (for stage prediction)
    // Q(s) = Z_prev(s) in Lagrange basis on (0, C0, C1, 1)
    double prev_Z[3][3] = {};
    double prev_h = 0.0;

    const double newton_tol = std::max(10.0 * 2.22e-16 / rtol, std::min(0.03, std::sqrt(rtol)));
    const int MAX_STEPS = 500000;

    for (int step = 0; step < MAX_STEPS; ++step) {
        if (t >= t1) break;
        bool last_step = false;
        if (t + h * 1.0001 >= t1) {
            h = t1 - t;
            last_step = true;
        }
        if (h < 1e-15 * std::max(1.0, std::fabs(t))) return false;

        double sc[3];
        for (int i = 0; i < 3; ++i) sc[i] = atol + rtol * std::fabs(y[i]);

        if (!have_jac) {
            rober_jac(k1, k2, k3, y, J);
            have_jac = true;
            have_lu = false;
        }

        if (!have_lu || std::fabs(h - h_lu) > 1e-12 * h_lu) {
            double fac_r = GAMMA / h;
            double Mr[3][3];
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) Mr[i][j] = -J[i][j];
                Mr[i][i] += fac_r;
            }
            cpx fac_c(ALPHA / h, BETA / h);
            cpx Mc[3][3];
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) Mc[i][j] = cpx(-J[i][j], 0.0);
                Mc[i][i] += fac_c;
            }
            if (!lu_real.factor(Mr) || !lu_cpx.factor(Mc)) {
                h *= 0.5;
                have_lu = false;
                continue;
            }
            have_lu = true;
            h_lu = h;
        }

        // Initial guess for Z (zero on first step or extrapolated from previous step)
        if (first_step || last_rejected) {
            for (int s = 0; s < 3; ++s)
                for (int i = 0; i < 3; ++i) { Z[s][i] = 0.0; W[s][i] = 0.0; }
        } else {
            // Cubic Lagrange extrapolation from previous step (0, C0, C1, 1) shifted by 1
            double ratio = h / prev_h;
            double s_pts[3] = {1.0 + C0 * ratio, 1.0 + C1 * ratio, 1.0 + ratio};
            for (int s = 0; s < 3; ++s) {
                double q = s_pts[s];
                // Lagrange basis at nodes 0, C0, C1, 1 (value at 0 is 0, shifted by -prev_Z[2])
                // Actually: y_prev(theta) - y_prev(1) for theta = 1 + c*ratio
                // Nodes: 0 (val -Z2), C0 (val Z0-Z2), C1 (val Z1-Z2), 1 (val 0)
                double l0 = (q - C0) * (q - C1) * (q - 1.0) / ((-C0) * (-C1) * (-1.0));
                double l1 = q * (q - C1) * (q - 1.0) / (C0 * (C0 - C1) * (C0 - 1.0));
                double l2 = q * (q - C0) * (q - 1.0) / (C1 * (C1 - C0) * (C1 - 1.0));
                for (int i = 0; i < 3; ++i) {
                    Z[s][i] = l0 * (-prev_Z[2][i]) + l1 * (prev_Z[0][i] - prev_Z[2][i]) + l2 * (prev_Z[1][i] - prev_Z[2][i]);
                }
            }
            for (int i = 0; i < 3; ++i) {
                W[0][i] = TI00 * Z[0][i] + TI01 * Z[1][i] + TI02 * Z[2][i];
                W[1][i] = TI10 * Z[0][i] + TI11 * Z[1][i] + TI12 * Z[2][i];
                W[2][i] = TI20 * Z[0][i] + TI21 * Z[1][i] + TI22 * Z[2][i];
            }
        }

        // Simplified Newton iteration
        bool converged = false;
        double theta = 0.0;
        double d_prev = 0.0;
        double fac_r = GAMMA / h;
        double fac_a = ALPHA / h;
        double fac_b = BETA / h;
        int n_iter = 0;

        for (int it = 0; it < 7; ++it) {
            n_iter = it + 1;
            double F[3][3];
            for (int s = 0; s < 3; ++s) {
                double ys[3] = {y[0] + Z[s][0], y[1] + Z[s][1], y[2] + Z[s][2]};
                rober_rhs(k1, k2, k3, ys, F[s]);
            }

            // Transform F to eigenspace: rhs_w = TI * F - diag(GAMMA/h, (ALPHA+i*BETA)/h) * W
            double rhs0[3];
            cpx rhsc[3];
            for (int i = 0; i < 3; ++i) {
                double f0t = TI00 * F[0][i] + TI01 * F[1][i] + TI02 * F[2][i];
                double f1t = TI10 * F[0][i] + TI11 * F[1][i] + TI12 * F[2][i];
                double f2t = TI20 * F[0][i] + TI21 * F[1][i] + TI22 * F[2][i];
                rhs0[i] = f0t - fac_r * W[0][i];
                rhsc[i] = cpx(f1t - (fac_a * W[1][i] - fac_b * W[2][i]),
                              f2t - (fac_b * W[1][i] + fac_a * W[2][i]));
            }

            double dw0[3];
            cpx dwc[3];
            lu_real.solve(rhs0, dw0);
            lu_cpx.solve(rhsc, dwc);

            double d_norm2 = 0.0;
            for (int i = 0; i < 3; ++i) {
                double d0i = dw0[i];
                double d1i = dwc[i].real();
                double d2i = dwc[i].imag();
                W[0][i] += d0i;
                W[1][i] += d1i;
                W[2][i] += d2i;
                double s0 = d0i / sc[i], s1 = d1i / sc[i], s2 = d2i / sc[i];
                d_norm2 += s0 * s0 + s1 * s1 + s2 * s2;
            }
            double d_norm = std::sqrt(d_norm2 / 9.0);

            for (int i = 0; i < 3; ++i) {
                Z[0][i] = T00 * W[0][i] + T01 * W[1][i] + T02 * W[2][i];
                Z[1][i] = T10 * W[0][i] + T11 * W[1][i] + T12 * W[2][i];
                Z[2][i] = T20 * W[0][i] + W[1][i];
            }

            if (it > 0) {
                theta = d_norm / d_prev;
                if (theta >= 1.0) break;
                double eta = theta / (1.0 - theta);
                // Check convergence
                if (eta * d_norm < newton_tol) {
                    converged = true;
                    break;
                }
                // Check if cannot converge in remaining iterations
                double rem = std::pow(theta, 6 - it) / (1.0 - theta) * d_norm;
                if (rem > newton_tol * 10.0 && it >= 2) break;
            } else {
                if (d_norm < 1e-13) {
                    converged = true;
                    break;
                }
            }
            d_prev = d_norm;
        }

        if (!converged) {
            last_rejected = true;
            if (!have_jac) {
                h *= 0.5;
            } else {
                // Recompute Jacobian if it wasn't fresh; otherwise halve h
                h *= 0.5;
                have_jac = false;
            }
            have_lu = false;
            continue;
        }

        // Embedded error estimate
        double y_new[3] = {y[0] + Z[2][0], y[1] + Z[2][1], y[2] + Z[2][2]};
        double err_rhs[3], err_vec[3];
        for (int i = 0; i < 3; ++i) {
            err_rhs[i] = f0[i] + (E0 * Z[0][i] + E1 * Z[1][i] + E2 * Z[2][i]) / h;
        }
        lu_real.solve(err_rhs, err_vec);

        double sc_err[3];
        for (int i = 0; i < 3; ++i) sc_err[i] = atol + rtol * std::max(std::fabs(y[i]), std::fabs(y_new[i]));
        double err2 = 0.0;
        for (int i = 0; i < 3; ++i) {
            double r = err_vec[i] / sc_err[i];
            err2 += r * r;
        }
        double err = std::sqrt(err2 / 3.0);

        // If error > 1 on first try or rejected, apply Hairer's second-order filtered error check
        if (err > 1.0 && (first_step || last_rejected)) {
            double y_tmp[3] = {y[0] + err_vec[0], y[1] + err_vec[1], y[2] + err_vec[2]};
            double f_tmp[3];
            rober_rhs(k1, k2, k3, y_tmp, f_tmp);
            for (int i = 0; i < 3; ++i) {
                err_rhs[i] = f_tmp[i] + (E0 * Z[0][i] + E1 * Z[1][i] + E2 * Z[2][i]) / h;
            }
            lu_real.solve(err_rhs, err_vec);
            err2 = 0.0;
            for (int i = 0; i < 3; ++i) {
                double r = err_vec[i] / sc_err[i];
                err2 += r * r;
            }
            err = std::sqrt(err2 / 3.0);
        }

        // Compute optimal step size factor
        double safety = 0.9 * (2.0 * 7.0 + 1.0) / (2.0 * 7.0 + n_iter);
        double fac = safety * std::pow(std::max(err, 1e-16), -0.25);
        fac = std::min(5.0, std::max(0.2, fac));

        if (err <= 1.0) {
            // Accept step!
            double h_new = h * fac;
            if (!first_step && !last_rejected) {
                // Gustafsson predictive controller
                double fac_g = safety * (h / h_old) * std::pow(std::max(err, 1e-16), -0.25)
                               * std::pow(std::max(err_old, 1e-16) / std::max(err, 1e-16), 0.25);
                fac_g = std::min(5.0, std::max(0.2, fac_g));
                h_new = std::min(h_new, h * fac_g);
            }
            if (last_rejected) h_new = std::min(h_new, h);

            t += h;
            h_old = h;
            err_old = std::max(err, 1e-2);
            prev_h = h;
            for (int s = 0; s < 3; ++s)
                for (int i = 0; i < 3; ++i) prev_Z[s][i] = Z[s][i];

            y[0] = y_new[0]; y[1] = y_new[1]; y[2] = y_new[2];
            rober_rhs(k1, k2, k3, y, f0);
            first_step = false;
            last_rejected = false;

            // Keep Jacobian/LU if convergence was super fast and h barely changed
            if (theta > 0.001 || n_iter > 3) {
                have_jac = false;
            }
            double ratio = h_new / h;
            if (have_jac && ratio >= 1.0 && ratio <= 1.2) {
                h_new = h; // keep LU!
            } else {
                have_lu = false;
            }
            h = h_new;
            if (last_step) break;
        } else {
            last_rejected = true;
            h *= std::min(0.5, fac);
            have_lu = false;
        }
    }

    y_out[0] = y[0]; y_out[1] = y[1]; y_out[2] = y[2];
    return true;
}

static PyObject *solve_robertson(PyObject *self, PyObject *args) {
    double t0, t1, y0_0, y0_1, y0_2, k1, k2, k3;
    if (!PyArg_ParseTuple(args, "dddddddd", &t0, &t1, &y0_0, &y0_1, &y0_2, &k1, &k2, &k3)) {
        return NULL;
    }
    double y0[3] = {y0_0, y0_1, y0_2};
    double yout[3] = {0.0, 0.0, 0.0};
    bool ok = integrate_robertson(t0, t1, y0, k1, k2, k3, 1e-9, 1e-11, yout);
    if (!ok) {
        Py_RETURN_NONE;
    }
    PyObject *res = PyList_New(3);
    PyList_SET_ITEM(res, 0, PyFloat_FromDouble(yout[0]));
    PyList_SET_ITEM(res, 1, PyFloat_FromDouble(yout[1]));
    PyList_SET_ITEM(res, 2, PyFloat_FromDouble(yout[2]));
    return res;
}

static PyMethodDef RoberMethods[] = {
    {"solve_robertson", solve_robertson, METH_VARARGS, "Fast pure C++ Hairer RADAU5 for Robertson ODE."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef robermodule = {
    PyModuleDef_HEAD_INIT,
    "_robertson_ext",
    NULL,
    -1,
    RoberMethods
};

PyMODINIT_FUNC PyInit__robertson_ext(void) {
    return PyModule_Create(&robermodule);
}
