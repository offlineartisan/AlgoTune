#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <string.h>
#include <algorithm>
#include <complex>

/*
 * Hairer & Wanner RADAU5 (3-stage, order-5 L-stable Radau IIA)
 * specialized for the 8-variable stiff HIRES ODE system with exact analytical Jacobian.
 */

static PyObject *k_t0, *k_t1, *k_y0, *k_constants;

/* Exact RADAU5 Butcher & transformation constants (from Hairer & Wanner, Solving ODEs II) */
static constexpr double C1 = 0.15505102572168219018027159252941; /* (4 - sqrt(6)) / 10 */
static constexpr double C2 = 0.64494897427831780981972840747059; /* (4 + sqrt(6)) / 10 */
static constexpr double C3 = 1.0;

/* Eigenvalues of A^{-1}: GAMMA (real), ALPHA +- i*BETA (complex) */
static constexpr double GAMMA = 3.63783425274449573220841851357778;
static constexpr double ALPHA = 2.68108287362775213389579074321111;
static constexpr double BETA  = 3.05043019924741056942637762478757;

/* T and TI = T^{-1} such that TI * A^{-1} * T = diag(GAMMA, [ALPHA -BETA; BETA ALPHA]) */
static constexpr double T11 =  9.1232394870892942792e-2;
static constexpr double T12 = -0.14125529502095420843;
static constexpr double T13 = -3.0029194105147424492e-2;
static constexpr double T21 =  0.24171793270710701896;
static constexpr double T22 =  0.20412935229379993199;
static constexpr double T23 =  0.38294211275726193779;
static constexpr double T31 =  0.96604818261509293619;
static constexpr double T32 =  1.0;
static constexpr double T33 =  0.0;

static constexpr double TI11 =  4.3255798900631553510;
static constexpr double TI12 =  0.33919925181580986954;
static constexpr double TI13 =  0.54177053993587487119;
static constexpr double TI21 = -4.1787185915519047273;
static constexpr double TI22 = -0.32768282076106238708;
static constexpr double TI23 =  0.47662355450055045196;
static constexpr double TI31 = -0.50287263494578687595;
static constexpr double TI32 =  2.5719269498556054292;
static constexpr double TI33 = -0.59603920482822492497;

/* Error estimator coefficients: e = (E1*z1 + E2*z2 + E3*z3)/h + f0, solved by (GAMMA/h I - J) */
static constexpr double E1 = -13.0 / 3.0 - 7.0 * 2.4494897427831780981972840747059 / 3.0; /* (-13 - 7*sqrt(6))/3 */
static constexpr double E2 = -13.0 / 3.0 + 7.0 * 2.4494897427831780981972840747059 / 3.0; /* (-13 + 7*sqrt(6))/3 */
static constexpr double E3 = -1.0 / 3.0;

static inline void hires_f(const double c[12], const double y[8], double f[8]) {
    double c1 = c[0], c2 = c[1], c3 = c[2], c4 = c[3], c5 = c[4], c6 = c[5];
    double c7 = c[6], c8 = c[7], c9 = c[8], c10 = c[9], c11 = c[10], c12 = c[11];
    double y0 = y[0], y1 = y[1], y2 = y[2], y3 = y[3];
    double y4 = y[4], y5 = y[5], y6 = y[6], y7 = y[7];
    double nl = c10 * y5 * y7;
    double r67 = nl - c12 * y6;
    f[0] = -c1 * y0 + c2 * y1 + c3 * y2 + c4;
    f[1] =  c1 * y0 - c5 * y1;
    f[2] = -c6 * y2 + c2 * y3 + c7 * y4;
    f[3] =  c3 * y1 + c1 * y2 - c8 * y3;
    f[4] = -c9 * y4 + c2 * (y5 + y6);
    f[5] = -nl + c11 * (y3 + y6) + c1 * y4 - c2 * y5;
    f[6] =  r67;
    f[7] = -r67;
}

static inline void hires_jac(const double c[12], const double y[8], double J[8][8]) {
    memset(J, 0, 64 * sizeof(double));
    double c1 = c[0], c2 = c[1], c3 = c[2], c5 = c[4], c6 = c[5];
    double c7 = c[6], c8 = c[7], c9 = c[8], c10 = c[9], c11 = c[10], c12 = c[11];
    double c10y7 = c10 * y[7];
    double c10y5 = c10 * y[5];

    J[0][0] = -c1; J[0][1] = c2;  J[0][2] = c3;
    J[1][0] =  c1; J[1][1] = -c5;
    J[2][2] = -c6; J[2][3] = c2;  J[2][4] = c7;
    J[3][1] =  c3; J[3][2] = c1;  J[3][3] = -c8;
    J[4][4] = -c9; J[4][5] = c2;  J[4][6] = c2;
    J[5][3] = c11; J[5][4] = c1;  J[5][5] = -c10y7 - c2; J[5][6] = c11; J[5][7] = -c10y5;
    J[6][5] =  c10y7; J[6][6] = -c12; J[6][7] =  c10y5;
    J[7][5] = -c10y7; J[7][6] =  c12; J[7][7] = -c10y5;
}

/* 8x8 real LU factorization with partial pivoting */
static inline bool lu_factor_real(double A[8][8], int piv[8]) {
    for (int i = 0; i < 8; i++) piv[i] = i;
    for (int k = 0; k < 8; k++) {
        int p = k;
        double maxv = fabs(A[k][k]);
        for (int i = k + 1; i < 8; i++) {
            double v = fabs(A[i][k]);
            if (v > maxv) { maxv = v; p = i; }
        }
        if (maxv < 1e-30) return false;
        if (p != k) {
            std::swap(piv[k], piv[p]);
            for (int j = 0; j < 8; j++) std::swap(A[k][j], A[p][j]);
        }
        double inv = 1.0 / A[k][k];
        for (int i = k + 1; i < 8; i++) {
            double f = A[i][k] * inv;
            A[i][k] = f;
            for (int j = k + 1; j < 8; j++) A[i][j] -= f * A[k][j];
        }
    }
    return true;
}

static inline void lu_solve_real(const double LU[8][8], const int piv[8], double b[8]) {
    double x[8];
    for (int i = 0; i < 8; i++) x[i] = b[piv[i]];
    for (int i = 1; i < 8; i++) {
        double s = x[i];
        for (int j = 0; j < i; j++) s -= LU[i][j] * x[j];
        x[i] = s;
    }
    for (int i = 7; i >= 0; i--) {
        double s = x[i];
        for (int j = i + 1; j < 8; j++) s -= LU[i][j] * x[j];
        x[i] = s / LU[i][i];
    }
    for (int i = 0; i < 8; i++) b[i] = x[i];
}

/* 8x8 complex LU factorization with partial pivoting */
static inline bool lu_factor_cplx(double Ar[8][8], double Ai[8][8], int piv[8]) {
    for (int i = 0; i < 8; i++) piv[i] = i;
    for (int k = 0; k < 8; k++) {
        int p = k;
        double maxv = Ar[k][k] * Ar[k][k] + Ai[k][k] * Ai[k][k];
        for (int i = k + 1; i < 8; i++) {
            double v = Ar[i][k] * Ar[i][k] + Ai[i][k] * Ai[i][k];
            if (v > maxv) { maxv = v; p = i; }
        }
        if (maxv < 1e-60) return false;
        if (p != k) {
            std::swap(piv[k], piv[p]);
            for (int j = 0; j < 8; j++) {
                std::swap(Ar[k][j], Ar[p][j]);
                std::swap(Ai[k][j], Ai[p][j]);
            }
        }
        double denom = 1.0 / (Ar[k][k] * Ar[k][k] + Ai[k][k] * Ai[k][k]);
        double dr = Ar[k][k] * denom;
        double di = -Ai[k][k] * denom;
        for (int i = k + 1; i < 8; i++) {
            double fr = Ar[i][k] * dr - Ai[i][k] * di;
            double fi = Ar[i][k] * di + Ai[i][k] * dr;
            Ar[i][k] = fr;
            Ai[i][k] = fi;
            for (int j = k + 1; j < 8; j++) {
                Ar[i][j] -= fr * Ar[k][j] - fi * Ai[k][j];
                Ai[i][j] -= fr * Ai[k][j] + fi * Ar[k][j];
            }
        }
    }
    return true;
}

static inline void lu_solve_cplx(
    const double LUr[8][8], const double LUi[8][8], const int piv[8],
    double br[8], double bi[8]
) {
    double xr[8], xi[8];
    for (int i = 0; i < 8; i++) { xr[i] = br[piv[i]]; xi[i] = bi[piv[i]]; }
    for (int i = 1; i < 8; i++) {
        double sr = xr[i], si = xi[i];
        for (int j = 0; j < i; j++) {
            sr -= LUr[i][j] * xr[j] - LUi[i][j] * xi[j];
            si -= LUr[i][j] * xi[j] + LUi[i][j] * xr[j];
        }
        xr[i] = sr; xi[i] = si;
    }
    for (int i = 7; i >= 0; i--) {
        double sr = xr[i], si = xi[i];
        for (int j = i + 1; j < 8; j++) {
            sr -= LUr[i][j] * xr[j] - LUi[i][j] * xi[j];
            si -= LUr[i][j] * xi[j] + LUi[i][j] * xr[j];
        }
        double denom = 1.0 / (LUr[i][i] * LUr[i][i] + LUi[i][i] * LUi[i][i]);
        xr[i] = (sr * LUr[i][i] + si * LUi[i][i]) * denom;
        xi[i] = (si * LUr[i][i] - sr * LUi[i][i]) * denom;
    }
    for (int i = 0; i < 8; i++) { br[i] = xr[i]; bi[i] = xi[i]; }
}

static void integrate_radau5(const double c[12], double t0, double t1, double y[8]) {
    if (t1 == t0) return;
    const double rtol = 1e-8;
    const double atol = 1e-11;
    const double newton_tol = std::max(10.0 * 2.22e-16 / rtol, std::min(0.03, pow(rtol, 0.5)));

    double t = t0;
    double f0[8], J[8][8];
    hires_f(c, y, f0);

    /* Initial step size heuristic */
    double fnorm = 0.0;
    for (int i = 0; i < 8; i++) {
        double sc = atol + rtol * fabs(y[i]);
        double v = f0[i] / sc;
        fnorm += v * v;
    }
    fnorm = sqrt(fnorm / 8.0);
    double h = (fnorm > 1e-10) ? (0.01 / fnorm) : 1e-4;
    h = std::min(h, 0.1 * (t1 - t0));
    if (h < 1e-8) h = 1e-8;

    double LU_r[8][8], LU_cr[8][8], LU_ci[8][8];
    int piv_r[8], piv_c[8];
    bool jac_current = false;
    bool lu_current = false;

    /* Collocation polynomial coeffs for initial guess from previous step */
    double col_a[8], col_b[8], col_c[8];
    bool have_sol = false;
    double h_prev = h;

    double z1[8], z2[8], z3[8];
    double w1[8], w2[8], w3[8];
    double scale[8];

    int nsteps = 0;
    while (t < t1 - 1e-14 * (fabs(t1) + 1.0) && nsteps < 100000) {
        if (t + h > t1) {
            h = t1 - t;
            lu_current = false;
        }

        for (int i = 0; i < 8; i++) scale[i] = atol + rtol * fabs(y[i]);

        if (!jac_current) {
            hires_jac(c, y, J);
            jac_current = true;
            lu_current = false;
        }

        bool step_accepted = false;
        while (!step_accepted) {
            if (!lu_current) {
                double g_h = GAMMA / h;
                double a_h = ALPHA / h;
                double b_h = BETA / h;
                for (int i = 0; i < 8; i++) {
                    for (int j = 0; j < 8; j++) {
                        double negJ = -J[i][j];
                        LU_r[i][j]  = negJ + ((i == j) ? g_h : 0.0);
                        LU_cr[i][j] = negJ + ((i == j) ? a_h : 0.0);
                        LU_ci[i][j] = (i == j) ? b_h : 0.0;
                    }
                }
                if (!lu_factor_real(LU_r, piv_r) || !lu_factor_cplx(LU_cr, LU_ci, piv_c)) {
                    h *= 0.5;
                    continue;
                }
                lu_current = true;
            }

            /* Initial guess for stages z1, z2, z3 (extrapolated from previous step or 0) */
            if (have_sol) {
                double r = h / h_prev;
                double s1 = 1.0 + r * C1;
                double s2 = 1.0 + r * C2;
                double s3 = 1.0 + r * C3;
                for (int i = 0; i < 8; i++) {
                    /* Evaluate collocation polynomial Q(s) - Q(1) where Q(1)=y_curr:
                     * Q(s) = y_old + s*(col_a + (s - C1)*(col_b + (s - C2)*col_c))
                     * At s = 1: Q(1) = y_curr. So z(s) = Q(s) - Q(1). */
                    double q1 = col_a[i] + (1.0 - C1) * (col_b[i] + (1.0 - C2) * col_c[i]);
                    z1[i] = s1 * (col_a[i] + (s1 - C1) * (col_b[i] + (s1 - C2) * col_c[i])) - q1;
                    z2[i] = s2 * (col_a[i] + (s2 - C1) * (col_b[i] + (s2 - C2) * col_c[i])) - q1;
                    z3[i] = s3 * (col_a[i] + (s3 - C1) * (col_b[i] + (s3 - C2) * col_c[i])) - q1;
                    w1[i] = TI11 * z1[i] + TI12 * z2[i] + TI13 * z3[i];
                    w2[i] = TI21 * z1[i] + TI22 * z2[i] + TI23 * z3[i];
                    w3[i] = TI31 * z1[i] + TI32 * z2[i] + TI33 * z3[i];
                }
            } else {
                for (int i = 0; i < 8; i++) {
                    z1[i] = z2[i] = z3[i] = 0.0;
                    w1[i] = w2[i] = w3[i] = 0.0;
                }
            }

            /* Simplified Newton iterations */
            double g_h = GAMMA / h;
            double a_h = ALPHA / h;
            double b_h = BETA / h;
            double dnorm_old = 0.0;
            double theta = 0.0;
            bool converged = false;
            int n_iter = 0;

            for (int iter = 0; iter < 7; iter++) {
                n_iter = iter + 1;
                double yt[8], f1[8], f2[8], f3[8];
                for (int i = 0; i < 8; i++) yt[i] = y[i] + z1[i];
                hires_f(c, yt, f1);
                for (int i = 0; i < 8; i++) yt[i] = y[i] + z2[i];
                hires_f(c, yt, f2);
                for (int i = 0; i < 8; i++) yt[i] = y[i] + z3[i];
                hires_f(c, yt, f3);

                double rhs1[8], rhs2[8], rhs3[8];
                for (int i = 0; i < 8; i++) {
                    double tf1 = TI11 * f1[i] + TI12 * f2[i] + TI13 * f3[i];
                    double tf2 = TI21 * f1[i] + TI22 * f2[i] + TI23 * f3[i];
                    double tf3 = TI31 * f1[i] + TI32 * f2[i] + TI33 * f3[i];
                    rhs1[i] = tf1 - g_h * w1[i];
                    rhs2[i] = tf2 - a_h * w2[i] + b_h * w3[i];
                    rhs3[i] = tf3 - b_h * w2[i] - a_h * w3[i];
                }

                lu_solve_real(LU_r, piv_r, rhs1);
                lu_solve_cplx(LU_cr, LU_ci, piv_c, rhs2, rhs3);

                double dnorm = 0.0;
                for (int i = 0; i < 8; i++) {
                    w1[i] += rhs1[i];
                    w2[i] += rhs2[i];
                    w3[i] += rhs3[i];
                    z1[i] = T11 * w1[i] + T12 * w2[i] + T13 * w3[i];
                    z2[i] = T21 * w1[i] + T22 * w2[i] + T23 * w3[i];
                    z3[i] = T31 * w1[i] + T32 * w2[i]; /* T33 == 0 */
                    double inv_s = 1.0 / scale[i];
                    double d1 = rhs1[i] * inv_s;
                    double d2 = rhs2[i] * inv_s;
                    double d3 = rhs3[i] * inv_s;
                    dnorm += d1 * d1 + d2 * d2 + d3 * d3;
                }
                dnorm = sqrt(dnorm / 24.0);

                if (iter > 0) {
                    theta = dnorm / std::max(dnorm_old, 1e-30);
                    if (theta >= 1.0) break;
                    double eta = theta / (1.0 - theta);
                    if (eta * dnorm < newton_tol) {
                        converged = true;
                        break;
                    }
                    if (pow(theta, 6 - iter) / (1.0 - theta) * dnorm > newton_tol) {
                        break;
                    }
                } else if (dnorm < 0.01 * newton_tol) {
                    converged = true;
                    break;
                }
                dnorm_old = dnorm;
            }

            if (!converged) {
                if (!jac_current) {
                    hires_jac(c, y, J);
                    jac_current = true;
                    lu_current = false;
                } else {
                    h *= 0.5;
                    lu_current = false;
                }
                continue;
            }

            /* Embedded error estimate */
            double err_rhs[8];
            double inv_h = 1.0 / h;
            for (int i = 0; i < 8; i++) {
                err_rhs[i] = f0[i] + (E1 * z1[i] + E2 * z2[i] + E3 * z3[i]) * inv_h;
            }
            lu_solve_real(LU_r, piv_r, err_rhs);

            double err = 0.0;
            for (int i = 0; i < 8; i++) {
                double sc = atol + rtol * std::max(fabs(y[i]), fabs(y[i] + z3[i]));
                double v = err_rhs[i] / sc;
                err += v * v;
            }
            err = sqrt(err / 8.0);

            if (err > 1.0) {
                /* Retry once with filtered error if first step or very stiff */
                double y_err[8], f_err[8];
                for (int i = 0; i < 8; i++) y_err[i] = y[i] + err_rhs[i];
                hires_f(c, y_err, f_err);
                for (int i = 0; i < 8; i++) {
                    err_rhs[i] = f_err[i] + (E1 * z1[i] + E2 * z2[i] + E3 * z3[i]) * inv_h;
                }
                lu_solve_real(LU_r, piv_r, err_rhs);
                double err2 = 0.0;
                for (int i = 0; i < 8; i++) {
                    double sc = atol + rtol * std::max(fabs(y[i]), fabs(y[i] + z3[i]));
                    double v = err_rhs[i] / sc;
                    err2 += v * v;
                }
                err2 = sqrt(err2 / 8.0);
                if (err2 < err) err = err2;
            }

            double safety = 0.9 * (2 * 7 + 1) / (double)(2 * 7 + n_iter);
            double factor = safety * pow(std::max(err, 1e-12), -0.25);

            if (err <= 1.0) {
                /* Accept step */
                t += h;
                h_prev = h;
                for (int i = 0; i < 8; i++) {
                    /* Store Newton divided-difference collocation polynomial over [0, 1] at 0, C1, C2, 1 */
                    double d1 = z1[i] / C1;
                    double d2 = (z2[i] - z1[i]) / (C2 - C1);
                    double d3 = (z3[i] - z2[i]) / (C3 - C2);
                    double dd1 = (d2 - d1) / C2;
                    double dd2 = (d3 - d2) / (C3 - C1);
                    col_a[i] = d1;
                    col_b[i] = dd1;
                    col_c[i] = (dd2 - dd1) / C3;
                    y[i] += z3[i];
                }
                have_sol = true;
                hires_f(c, y, f0);
                nsteps++;

                double h_new = h * std::min(10.0, std::max(0.2, factor));
                /* Reuse Jacobian & LU if convergence is super fast and step size barely changed */
                double h_ratio = h_new / h;
                if (theta <= 0.001 && h_ratio >= 1.0 && h_ratio <= 1.2) {
                    /* Keep h, J, LU unchanged! */
                } else {
                    h = h_new;
                    lu_current = false;
                    if (theta > 0.001 || n_iter > 3) {
                        jac_current = false;
                    }
                }
                step_accepted = true;
            } else {
                /* Reject step */
                double fac = std::min(0.5, std::max(0.1, factor));
                h *= fac;
                lu_current = false;
                if (!jac_current) {
                    hires_jac(c, y, J);
                    jac_current = true;
                }
            }
        }
    }
}

static PyObject *solve_hires(PyObject *self, PyObject *problem) {
    PyObject *t0_obj = PyDict_GetItem(problem, k_t0);
    PyObject *t1_obj = PyDict_GetItem(problem, k_t1);
    PyObject *y0_obj = PyDict_GetItem(problem, k_y0);
    PyObject *c_obj  = PyDict_GetItem(problem, k_constants);
    if (!t0_obj || !t1_obj || !y0_obj || !c_obj) {
        PyErr_SetString(PyExc_KeyError, "Missing required problem keys");
        return NULL;
    }

    double t0 = PyFloat_AsDouble(t0_obj);
    double t1 = PyFloat_AsDouble(t1_obj);
    double y[8], c[12];

    PyObject *yseq = PySequence_Fast(y0_obj, "y0");
    PyObject *cseq = PySequence_Fast(c_obj, "constants");
    if (!yseq || !cseq) { Py_XDECREF(yseq); Py_XDECREF(cseq); return NULL; }
    PyObject **yitems = PySequence_Fast_ITEMS(yseq);
    PyObject **citems = PySequence_Fast_ITEMS(cseq);
    for (int i = 0; i < 8; i++) y[i] = PyFloat_AsDouble(yitems[i]);
    for (int i = 0; i < 12; i++) c[i] = PyFloat_AsDouble(citems[i]);
    Py_DECREF(yseq);
    Py_DECREF(cseq);

    integrate_radau5(c, t0, t1, y);

    PyObject *out = PyList_New(8);
    for (int i = 0; i < 8; i++) PyList_SET_ITEM(out, i, PyFloat_FromDouble(y[i]));
    return out;
}

static PyMethodDef methods[] = {
    {"solve", solve_hires, METH_O, "Solve HIRES stiff ODE with pure C++ RADAU5"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_hires_ext", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__hires_ext(void) {
    PyObject *m = PyModule_Create(&moduledef);
    if (!m) return NULL;
    k_t0 = PyUnicode_InternFromString("t0");
    k_t1 = PyUnicode_InternFromString("t1");
    k_y0 = PyUnicode_InternFromString("y0");
    k_constants = PyUnicode_InternFromString("constants");
    return m;
}
