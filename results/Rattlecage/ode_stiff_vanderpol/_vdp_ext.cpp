#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cmath>
#include <algorithm>
#include <limits>

// Exact Hairer & Wanner RADAU5 (3-stage order-5 Radau IIA) specialized for 2D Van der Pol oscillator.
// Zero heap allocations, pure register scalar 2x2 real & complex linear solves, analytical Jacobian.

static constexpr double C0 = 0.15505102572168222;
static constexpr double C1 = 0.6449489742783178;
static constexpr double C2 = 1.0;

static constexpr double E0 = -10.048809399827414;
static constexpr double E1 = 1.382142733160748;
static constexpr double E2 = -0.3333333333333333;

static constexpr double MU_R = 3.637834252744496;
static constexpr double MU_CR = 2.6810828736277523;
static constexpr double MU_CI = -3.050430199247411;

static constexpr double T00 = 0.09443876248897524, T01 = -0.1412552950209542,  T02 = 0.03002919410514742;
static constexpr double T10 = 0.2502131229653333,  T11 = 0.20412935229379994,  T12 = -0.3829421127572619;
static constexpr double T20 = 1.0,                 T21 = 1.0,                  T22 = 0.0;

static constexpr double TI00 = 4.178718591551904,  TI01 = 0.32768282076106237, TI02 = 0.5233764454994495;
static constexpr double TI10 = -4.178718591551904, TI11 = -0.32768282076106237, TI12 = 0.47662355450055044;
static constexpr double TI20 = 0.5028726349457868, TI21 = -2.571926949855605,  TI22 = 0.5960392048282249;

static constexpr double P00 = 10.048809399827414,  P01 = -25.62959144707664,   P02 = 15.580782047249224;
static constexpr double P10 = -1.382142733160748,  P11 = 10.296258113743303,   P12 = -8.914115380582556;
static constexpr double P20 = 0.3333333333333333,  P21 = -2.6666666666666665,  P22 = 3.3333333333333335;

static inline void vdp_rhs(double mu, double x, double v, double& dx, double& dv) {
    dx = v;
    dv = mu * ((1.0 - x * x) * v - x);
}

struct Real2x2Inv {
    double i00, i01, i10, i11;
    bool factor(double gamma, double j10, double j11) {
        // M = [[gamma, -1], [-j10, gamma - j11]]
        double a00 = gamma;
        double a01 = -1.0;
        double a10 = -j10;
        double a11 = gamma - j11;
        double det = a00 * a11 - a01 * a10;
        if (std::fabs(det) < 1e-300 || !std::isfinite(det)) return false;
        double inv_det = 1.0 / det;
        i00 = a11 * inv_det;
        i01 = -a01 * inv_det;
        i10 = -a10 * inv_det;
        i11 = a00 * inv_det;
        return true;
    }
    inline void solve(double r0, double r1, double& x0, double& x1) const {
        x0 = i00 * r0 + i01 * r1;
        x1 = i10 * r0 + i11 * r1;
    }
};

struct Cmplx2x2Inv {
    double i00r, i00i, i01r, i01i, i10r, i10i, i11r, i11i;
    bool factor(double ar, double ai, double j10, double j11) {
        // M = [[ar + i*ai, -1], [-j10, (ar - j11) + i*ai]]
        double a00r = ar, a00i = ai;
        double a11r = ar - j11, a11i = ai;
        // det = a00 * a11 - (-1)*(-j10) = a00 * a11 - j10
        double detr = (a00r * a11r - a00i * a11i) - j10;
        double deti = (a00r * a11i + a00i * a11r);
        double mag2 = detr * detr + deti * deti;
        if (mag2 < 1e-300 || !std::isfinite(mag2)) return false;
        double inv_m = 1.0 / mag2;
        double idr = detr * inv_m;
        double idi = -deti * inv_m;
        // inv = [[a11, 1], [j10, a00]] * (idr + i*idi)
        i00r = a11r * idr - a11i * idi;
        i00i = a11r * idi + a11i * idr;
        i01r = idr;
        i01i = idi;
        i10r = j10 * idr;
        i10i = j10 * idi;
        i11r = a00r * idr - a00i * idi;
        i11i = a00r * idi + a00i * idr;
        return true;
    }
    inline void solve(double r0r, double r0i, double r1r, double r1i,
                      double& x0r, double& x0i, double& x1r, double& x1i) const {
        x0r = (i00r * r0r - i00i * r0i) + (i01r * r1r - i01i * r1i);
        x0i = (i00r * r0i + i00i * r0r) + (i01r * r1i + i01i * r1r);
        x1r = (i10r * r0r - i10i * r0i) + (i11r * r1r - i11i * r1i);
        x1i = (i10r * r0i + i10i * r0r) + (i11r * r1i + i11i * r1r);
    }
};

static bool solve_vdp_radau5(double mu, double x0, double v0, double t0, double t1,
                             double rtol, double atol, double& x_out, double& v_out) {
    if (t0 == t1) {
        x_out = x0;
        v_out = v0;
        return true;
    }
    double dir = (t1 > t0) ? 1.0 : -1.0;
    double t = t0;
    double y0 = x0, y1 = v0;
    double f0, f1;
    vdp_rhs(mu, y0, y1, f0, f1);

    // Initial step size selection (Hairer / scipy select_initial_step)
    double s0 = atol + std::fabs(y0) * rtol;
    double s1 = atol + std::fabs(y1) * rtol;
    double d0 = std::sqrt(0.5 * ((y0 / s0) * (y0 / s0) + (y1 / s1) * (y1 / s1)));
    double d1 = std::sqrt(0.5 * ((f0 / s0) * (f0 / s0) + (f1 / s1) * (f1 / s1)));
    double h0 = (d0 < 1e-5 || d1 < 1e-5) ? 1e-6 : 0.01 * d0 / d1;
    double max_step = std::fabs(t1 - t0);
    if (h0 > max_step) h0 = max_step;

    double y1_0 = y0 + dir * h0 * f0;
    double y1_1 = y1 + dir * h0 * f1;
    double f1_0, f1_1;
    vdp_rhs(mu, y1_0, y1_1, f1_0, f1_1);
    double d2 = std::sqrt(0.5 * (((f1_0 - f0) / s0) * ((f1_0 - f0) / s0) +
                                 ((f1_1 - f1) / s1) * ((f1_1 - f1) / s1))) / h0;
    double h1 = (std::max(d1, d2) <= 1e-15) ? std::max(1e-6, h0 * 1e-3)
                                            : std::pow(0.01 / std::max(d1, d2), 0.25);
    double h_abs = std::min(100.0 * h0, h1);
    h_abs = std::min(h_abs, max_step);

    const double eps = std::numeric_limits<double>::epsilon();
    const double newton_tol = std::max(10.0 * eps / rtol, std::min(0.03, std::sqrt(rtol)));
    constexpr int NEWTON_MAXITER = 6;
    constexpr int MAX_STEPS = 200000;

    // Collocation polynomial coefficients Q[stage][dim] for initial guess
    bool has_sol = false;
    double Q0_0 = 0, Q1_0 = 0, Q2_0 = 0;
    double Q0_1 = 0, Q1_1 = 0, Q2_1 = 0;
    double h_abs_old = 0.0;
    double error_norm_old = 0.0;

    double j10 = -mu * (2.0 * y0 * y1 + 1.0);
    double j11 = mu * (1.0 - y0 * y0);
    bool current_jac = true;

    Real2x2Inv lu_real;
    Cmplx2x2Inv lu_cmplx;
    bool lu_valid = false;

    for (int step = 0; step < MAX_STEPS; ++step) {
        if (dir * (t - t1) >= 0.0) break;

        double rem = std::fabs(t1 - t);
        if (rem <= 10.0 * eps * std::max(std::fabs(t), std::fabs(t1))) break;

        double min_step = 10.0 * eps * std::max(std::fabs(t), 1.0);
        if (h_abs > rem) h_abs = rem;
        if (h_abs < min_step) h_abs = min_step;

        bool step_accepted = false;
        bool rejected = false;
        double h = 0.0;
        double y_new0 = y0, y_new1 = y1;
        double Z0_0, Z0_1, Z1_0, Z1_1, Z2_0, Z2_1;
        double error_norm = 0.0;
        double rate = 0.0;
        int n_iter = 0;

        while (!step_accepted) {
            if (h_abs < min_step) return false;
            h = dir * h_abs;
            double t_new = t + h;
            if (dir * (t_new - t1) > 0.0) {
                t_new = t1;
                h = t_new - t;
                h_abs = std::fabs(h);
                lu_valid = false;
            }

            if (!lu_valid) {
                if (!lu_real.factor(MU_R / h, j10, j11) ||
                    !lu_cmplx.factor(MU_CR / h, MU_CI / h, j10, j11)) {
                    h_abs *= 0.5;
                    continue;
                }
                lu_valid = true;
            }

            // Initial guess for stages Z and transformed W
            if (!has_sol) {
                Z0_0 = Z0_1 = Z1_0 = Z1_1 = Z2_0 = Z2_1 = 0.0;
            } else {
                auto eval_poly = [&](double tau, double& o0, double& o1) {
                    o0 = tau * (Q0_0 + tau * (Q1_0 + tau * Q2_0));
                    o1 = tau * (Q0_1 + tau * (Q1_1 + tau * Q2_1));
                };
                double ratio = h_abs / h_abs_old;
                double b0, b1;
                eval_poly(1.0, b0, b1);
                double p0, p1;
                eval_poly(1.0 + ratio * C0, p0, p1); Z0_0 = p0 - b0; Z0_1 = p1 - b1;
                eval_poly(1.0 + ratio * C1, p0, p1); Z1_0 = p0 - b0; Z1_1 = p1 - b1;
                eval_poly(1.0 + ratio * C2, p0, p1); Z2_0 = p0 - b0; Z2_1 = p1 - b1;
            }

            double W0_0 = TI00 * Z0_0 + TI01 * Z1_0 + TI02 * Z2_0;
            double W0_1 = TI00 * Z0_1 + TI01 * Z1_1 + TI02 * Z2_1;
            double W1_0 = TI10 * Z0_0 + TI11 * Z1_0 + TI12 * Z2_0;
            double W1_1 = TI10 * Z0_1 + TI11 * Z1_1 + TI12 * Z2_1;
            double W2_0 = TI20 * Z0_0 + TI21 * Z1_0 + TI22 * Z2_0;
            double W2_1 = TI20 * Z0_1 + TI21 * Z1_1 + TI22 * Z2_1;

            double scale0 = atol + std::fabs(y0) * rtol;
            double scale1 = atol + std::fabs(y1) * rtol;
            double inv_s0 = 1.0 / scale0;
            double inv_s1 = 1.0 / scale1;

            bool converged = false;
            double d_norm_old = 0.0;
            rate = 0.0;
            double mu_r_h = MU_R / h;
            double mu_cr_h = MU_CR / h;
            double mu_ci_h = MU_CI / h;

            for (n_iter = 0; n_iter < NEWTON_MAXITER; ++n_iter) {
                double F0_0, F0_1, F1_0, F1_1, F2_0, F2_1;
                vdp_rhs(mu, y0 + Z0_0, y1 + Z0_1, F0_0, F0_1);
                vdp_rhs(mu, y0 + Z1_0, y1 + Z1_1, F1_0, F1_1);
                vdp_rhs(mu, y0 + Z2_0, y1 + Z2_1, F2_0, F2_1);

                // Transform RHS: TI @ F - (MU/h) * W
                double r0_0 = TI00 * F0_0 + TI01 * F1_0 + TI02 * F2_0 - mu_r_h * W0_0;
                double r0_1 = TI00 * F0_1 + TI01 * F1_1 + TI02 * F2_1 - mu_r_h * W0_1;

                double r1_0 = TI10 * F0_0 + TI11 * F1_0 + TI12 * F2_0 - (mu_cr_h * W1_0 - mu_ci_h * W2_0);
                double r2_0 = TI20 * F0_0 + TI21 * F1_0 + TI22 * F2_0 - (mu_cr_h * W2_0 + mu_ci_h * W1_0);
                double r1_1 = TI10 * F0_1 + TI11 * F1_1 + TI12 * F2_1 - (mu_cr_h * W1_1 - mu_ci_h * W2_1);
                double r2_1 = TI20 * F0_1 + TI21 * F1_1 + TI22 * F2_1 - (mu_cr_h * W2_1 + mu_ci_h * W1_1);

                double dW0_0, dW0_1, dW1_0, dW2_0, dW1_1, dW2_1;
                lu_real.solve(r0_0, r0_1, dW0_0, dW0_1);
                lu_cmplx.solve(r1_0, r2_0, r1_1, r2_1, dW1_0, dW2_0, dW1_1, dW2_1);

                W0_0 += dW0_0; W0_1 += dW0_1;
                W1_0 += dW1_0; W1_1 += dW1_1;
                W2_0 += dW2_0; W2_1 += dW2_1;

                Z0_0 = T00 * W0_0 + T01 * W1_0 + T02 * W2_0;
                Z0_1 = T00 * W0_1 + T01 * W1_1 + T02 * W2_1;
                Z1_0 = T10 * W0_0 + T11 * W1_0 + T12 * W2_0;
                Z1_1 = T10 * W0_1 + T11 * W1_1 + T12 * W2_1;
                Z2_0 = T20 * W0_0 + T21 * W1_0;
                Z2_1 = T20 * W0_1 + T21 * W1_1;

                double sum_sq = (dW0_0 * inv_s0) * (dW0_0 * inv_s0) + (dW0_1 * inv_s1) * (dW0_1 * inv_s1)
                              + (dW1_0 * inv_s0) * (dW1_0 * inv_s0) + (dW1_1 * inv_s1) * (dW1_1 * inv_s1)
                              + (dW2_0 * inv_s0) * (dW2_0 * inv_s0) + (dW2_1 * inv_s1) * (dW2_1 * inv_s1);
                double d_norm = std::sqrt(sum_sq / 6.0);
                if (!std::isfinite(d_norm)) break;

                if (n_iter > 0) {
                    double theta = d_norm / d_norm_old;
                    if (theta >= 1.0) break;
                    rate = theta / (1.0 - theta);
                    double est = std::pow(theta, NEWTON_MAXITER - 1 - n_iter) / (1.0 - theta) * d_norm;
                    if (est > newton_tol) break;
                }
                if (n_iter > 0 && rate * d_norm < newton_tol) {
                    converged = true;
                    break;
                }
                if (d_norm < 1e-13) {
                    converged = true;
                    break;
                }
                d_norm_old = d_norm;
            }

            if (!converged) {
                if (!current_jac) {
                    j10 = -mu * (2.0 * y0 * y1 + 1.0);
                    j11 = mu * (1.0 - y0 * y0);
                    current_jac = true;
                    lu_valid = false;
                } else {
                    h_abs *= 0.5;
                    lu_valid = false;
                }
                continue;
            }

            y_new0 = y0 + Z2_0;
            y_new1 = y1 + Z2_1;

            double ze0 = (E0 * Z0_0 + E1 * Z1_0 + E2 * Z2_0) / h;
            double ze1 = (E0 * Z0_1 + E1 * Z1_1 + E2 * Z2_1) / h;
            double err0, err1;
            lu_real.solve(f0 + ze0, f1 + ze1, err0, err1);

            double sn0 = atol + std::max(std::fabs(y0), std::fabs(y_new0)) * rtol;
            double sn1 = atol + std::max(std::fabs(y1), std::fabs(y_new1)) * rtol;
            error_norm = std::sqrt(0.5 * ((err0 / sn0) * (err0 / sn0) + (err1 / sn1) * (err1 / sn1)));

            if (error_norm > 1.0 && !rejected) {
                double fe0, fe1;
                vdp_rhs(mu, y0 + err0, y1 + err1, fe0, fe1);
                lu_real.solve(fe0 + ze0, fe1 + ze1, err0, err1);
                error_norm = std::sqrt(0.5 * ((err0 / sn0) * (err0 / sn0) + (err1 / sn1) * (err1 / sn1)));
            }

            if (error_norm > 1.0 || !std::isfinite(error_norm)) {
                double safety = 0.9 * (2 * NEWTON_MAXITER + 1) / (2 * NEWTON_MAXITER + n_iter + 1);
                double fac = std::max(0.2, std::min(1.0, safety * std::pow(error_norm, -0.25)));
                h_abs *= fac;
                lu_valid = false;
                rejected = true;
            } else {
                step_accepted = true;
            }
        }

        // Accept step
        t += h;
        y0 = y_new0;
        y1 = y_new1;
        vdp_rhs(mu, y0, y1, f0, f1);

        // Save collocation polynomial Q = Z^T @ P
        Q0_0 = Z0_0 * P00 + Z1_0 * P10 + Z2_0 * P20;
        Q1_0 = Z0_0 * P01 + Z1_0 * P11 + Z2_0 * P21;
        Q2_0 = Z0_0 * P02 + Z1_0 * P12 + Z2_0 * P22;
        Q0_1 = Z0_1 * P00 + Z1_1 * P10 + Z2_1 * P20;
        Q1_1 = Z0_1 * P01 + Z1_1 * P11 + Z2_1 * P21;
        Q2_1 = Z0_1 * P02 + Z1_1 * P12 + Z2_1 * P22;

        // Predictive Gustafsson step-size controller
        double safety = 0.9 * (2 * NEWTON_MAXITER + 1) / (2 * NEWTON_MAXITER + n_iter + 1);
        double factor = safety * std::pow(std::max(error_norm, 1e-12), -0.25);
        if (has_sol && error_norm_old > 0.0) {
            double fac_g = safety * (h_abs / h_abs_old) *
                           std::pow(std::max(error_norm, 1e-12), -0.25) *
                           std::pow(std::max(error_norm_old, 1e-12) / std::max(error_norm, 1e-12), 0.25);
            factor = std::min(factor, fac_g);
        }
        factor = std::min(10.0, std::max(0.2, factor));
        if (rejected && factor > 1.0) factor = 1.0;

        h_abs_old = h_abs;
        error_norm_old = std::max(error_norm, 1e-4);
        has_sol = true;

        bool recompute_jac = (rate > 1e-3);
        if (recompute_jac) {
            j10 = -mu * (2.0 * y0 * y1 + 1.0);
            j11 = mu * (1.0 - y0 * y0);
            current_jac = true;
            lu_valid = false;
        } else {
            current_jac = false;
        }

        // Reuse LU if step size changed only slightly and Jacobian wasn't recomputed
        if (!recompute_jac && factor >= 1.0 && factor <= 1.2) {
            // Keep h_abs and lu_valid
        } else {
            h_abs *= factor;
            lu_valid = false;
        }
    }

    x_out = y0;
    v_out = y1;
    return true;
}

static PyObject* solve_vdp(PyObject* self, PyObject* args) {
    double mu, x0, v0, t0, t1;
    if (!PyArg_ParseTuple(args, "ddddd", &mu, &x0, &v0, &t0, &t1)) return nullptr;

    double xf = 0.0, vf = 0.0;
    if (!solve_vdp_radau5(mu, x0, v0, t0, t1, 1e-8, 1e-9, xf, vf)) {
        Py_RETURN_NONE;
    }
    PyObject* res = PyList_New(2);
    PyList_SET_ITEM(res, 0, PyFloat_FromDouble(xf));
    PyList_SET_ITEM(res, 1, PyFloat_FromDouble(vf));
    return res;
}

static PyMethodDef Methods[] = {
    {"solve_vdp", solve_vdp, METH_VARARGS, "Pure C++ Hairer RADAU5 Van der Pol solver"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_vdp_ext", nullptr, -1, Methods
};

PyMODINIT_FUNC PyInit__vdp_ext(void) {
    return PyModule_Create(&moduledef);
}
