#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cmath>
#include <cfloat>
#include <cstring>
#include <algorithm>
#include <vector>

static constexpr int N_INT = 26;
static constexpr int DEG = 14;
static double F_POLY[N_INT][DEG + 1];
static double G_POLY[N_INT][DEG]; // degree DEG-1 = 13 for 1/Gamma(u)
static double F_INF = 0.0;

// Precomputed tanh-sinh level 0, 1, 2 pairs (9 + 8 + 16 = 33 pairs)
static constexpr int TS_N0 = 9;
static constexpr int TS_N1 = 17;
static constexpr int TS_N2 = 33;
static double TS_H0 = 0.0;
static double TS_XJC[TS_N2];
static double TS_WJ[TS_N2];
static bool TABLE_INIT = false;

static void init_tables() {
    if (TABLE_INIT) return;
    constexpr int M = DEG;
    double cos_tbl[M][M];
    double x_nodes[M];
    const double pi = 3.1415926535897932384626433832795;
    for (int j = 0; j < M; ++j) {
        double theta = pi * (j + 0.5) / M;
        x_nodes[j] = std::cos(theta);
        for (int k = 0; k < M; ++k) {
            cos_tbl[k][j] = std::cos(k * theta);
        }
    }

    double T[DEG + 1][DEG + 1];
    std::memset(T, 0, sizeof(T));
    T[0][0] = 1.0;
    T[1][1] = 1.0;
    for (int k = 2; k <= DEG; ++k) {
        for (int p = 0; p <= k; ++p) {
            if (p >= 1) T[k][p] += 2.0 * T[k - 1][p - 1];
            T[k][p] -= T[k - 2][p];
        }
    }

    double cumulative = 0.0;
    for (int m = 0; m < N_INT; ++m) {
        double gval[M];
        for (int j = 0; j < M; ++j) {
            double u = m + 0.5 + 0.5 * x_nodes[j];
            gval[j] = 1.0 / std::tgamma(u);
        }
        double c[M];
        for (int k = 0; k < M; ++k) {
            double sum = 0.0;
            for (int j = 0; j < M; ++j) sum += gval[j] * cos_tbl[k][j];
            c[k] = (2.0 / M) * sum;
        }
        c[0] *= 0.5;

        // Monomial coefficients for g(u) = 1/Gamma(u)
        double gmono[M];
        std::memset(gmono, 0, sizeof(gmono));
        for (int k = 0; k < M; ++k) {
            double ck = c[k];
            for (int p = 0; p <= k; ++p) gmono[p] += ck * T[k][p];
        }
        for (int p = 0; p < M; ++p) G_POLY[m][p] = gmono[p];

        // Integrate g to F
        double C[DEG + 1];
        std::memset(C, 0, sizeof(C));
        C[1] += 0.5 * c[0];
        if (M > 1) C[2] += 0.5 * c[1] * 0.25;
        for (int k = 2; k < M; ++k) {
            C[k + 1] += 0.5 * c[k] / (2.0 * (k + 1));
            C[k - 1] -= 0.5 * c[k] / (2.0 * (k - 1));
        }

        double val_left = 0.0, val_right = 0.0;
        for (int k = 1; k <= DEG; ++k) {
            val_left += ((k & 1) ? -C[k] : C[k]);
            val_right += C[k];
        }
        C[0] = cumulative - val_left;
        double seg_integral = val_right - val_left;

        double mono[DEG + 1];
        std::memset(mono, 0, sizeof(mono));
        for (int k = 0; k <= DEG; ++k) {
            double ck = C[k];
            for (int p = 0; p <= k; ++p) mono[p] += ck * T[k][p];
        }
        for (int p = 0; p <= DEG; ++p) F_POLY[m][p] = mono[p];

        cumulative += seg_integral;
    }
    F_INF = cumulative;

    // Precompute SciPy tanhsinh base step and level 0, 1, 2 pairs
    double fmin = 4.0 * DBL_MIN;
    double tmax = std::asinh(std::log(2.0 / fmin - 1.0) / pi);
    TS_H0 = tmax / 8.0;
    const double pi_2 = pi * 0.5;
    int idx = 0;
    for (int lvl = 0; lvl <= 2; ++lvl) {
        double h = TS_H0 / (double)(1 << lvl);
        int jmax = 8 * (1 << lvl);
        int jstart = (lvl == 0) ? 0 : 1;
        int jstep = (lvl == 0) ? 1 : 2;
        for (int j = jstart; j <= jmax; j += jstep) {
            double jh = j * h;
            double u1 = pi_2 * std::cosh(jh);
            double u2 = pi_2 * std::sinh(jh);
            double wj = 0.0, xjc = 0.0;
            if (u2 < 350.0) {
                double cu2 = std::cosh(u2);
                wj = u1 / (cu2 * cu2);
                xjc = 1.0 / (std::exp(u2) * cu2);
            }
            if (lvl == 0 && j == 0) wj *= 0.5;
            TS_XJC[idx] = xjc;
            TS_WJ[idx] = wj;
            ++idx;
        }
    }
    TABLE_INIT = true;
}

static inline double eval_F(double t) {
    if (t >= (double)N_INT) return F_INF;
    int m = (int)t;
    double s = 2.0 * (t - (double)m) - 1.0;
    const double* p = F_POLY[m];
    double res = p[DEG];
    for (int i = DEG - 1; i >= 0; --i) res = res * s + p[i];
    return res;
}

static inline double eval_inv_gamma(double u) {
    if (u >= (double)N_INT) return 0.0;
    int m = (int)u;
    double s = 2.0 * (u - (double)m) - 1.0;
    const double* p = G_POLY[m];
    double res = p[DEG - 1];
    for (int i = DEG - 2; i >= 0; --i) res = res * s + p[i];
    return res;
}

static inline double eval_wb(double x, double a, double inv_ga, const double* bk, int max_k) {
    double s = inv_ga;
    double u = a + x;
    for (int k = 1; k <= max_k; ++k) {
        if (u >= (double)N_INT) break;
        s += bk[k] * eval_inv_gamma(u);
        u += x;
    }
    return s;
}

static inline bool integrate_one(double a, double b, double L, double U, double& out) {
    if (!(a > 0.0 && b >= 0.0 && b <= 100.0 && L >= 0.0 && U >= 0.0)) {
        return false;
    }
    if (U == L) {
        out = 0.0;
        return true;
    }
    double sign = 1.0;
    if (U < L) {
        double tmp = L; L = U; U = tmp;
        sign = -1.0;
    }

    const double inv_ga = (a < (double)N_INT) ? eval_inv_gamma(a) : (1.0 / std::tgamma(a));

    // Precompute bk[k] = b^k / k!
    double bk[64];
    bk[0] = 1.0;
    int max_k = 0;
    for (int k = 1; k < 64; ++k) {
        bk[k] = bk[k - 1] * b / (double)k;
        max_k = k;
        if (k > (int)b + 2 && bk[k] < 1e-18) break;
    }

    // Check SciPy tanhsinh level 2 first (only 33 pairs) so we match exact level-2 premature stops
    const double alpha = 0.5 * (U - L);
    double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0;
    double max_fjwj = 0.0;
    double xr_max = -1e300, fr_max = 0.0;
    double xl_min =  1e300, fl_min = 0.0;

    for (int p = 0; p < TS_N2; ++p) {
        double xjc = TS_XJC[p];
        double wj = TS_WJ[p] * alpha;
        if (wj == 0.0) continue;

        double xr = U - alpha * xjc;
        double xl = L + alpha * xjc;

        double term_r = 0.0, term_l = 0.0;
        if (xr > L && xr < U) {
            term_r = eval_wb(xr, a, inv_ga, bk, max_k) * wj;
            double atr = std::abs(term_r);
            if (atr > max_fjwj) max_fjwj = atr;
            if (xr > xr_max) { xr_max = xr; fr_max = term_r; }
        }
        if (xl > L && xl < U) {
            term_l = eval_wb(xl, a, inv_ga, bk, max_k) * wj;
            double atl = std::abs(term_l);
            if (atl > max_fjwj) max_fjwj = atl;
            if (xl < xl_min) { xl_min = xl; fl_min = term_l; }
        }
        double pair_sum = term_r + term_l;
        sum2 += pair_sum;
        if (p < TS_N1) {
            sum1 += pair_sum;
            if (p < TS_N0) sum0 += pair_sum;
        }
    }

    const double h2 = TS_H0 * 0.25;
    const double S2 = sum2 * h2;
    const double S1 = sum1 * (TS_H0 * 0.5);
    const double S0 = sum0 * TS_H0;

    const double eps = DBL_EPSILON;
    const double rtol = std::pow(eps, 0.75);
    const double d1 = std::abs(S2 - S1);
    const double d2 = std::abs(S2 - S0);
    const double d3 = eps * max_fjwj;
    const double d4 = std::max(std::abs(fr_max), std::abs(fl_min));
    const double d5 = eps * std::abs(S2);
    double temp = 0.0;
    if (d1 > 0.0) {
        if (d2 > 0.0) {
            temp = std::pow(d1, std::log(d1) / std::log(d2));
        } else {
            temp = 0.0;
        }
    }
    double aerr = std::max({temp, d1 * d1, d3, d4, d5});
    double rerr = aerr / std::abs(S2);

    if (rerr < rtol && std::isfinite(S2)) {
        out = sign * S2;
        return true;
    }

    // Otherwise, tanhsinh continues to level >= 3 and converges to the exact integral:
    // compute exact analytical integral via universal F(t) table!
    double sum = (U - L) * inv_ga;
    double bk_fact = 1.0;
    int min_k = (int)b + 2;
    for (int k = 1; k < 250; ++k) {
        double tL = (double)k * L + a;
        if (tL >= (double)N_INT) break;
        bk_fact *= b / (double)k;
        double tU = (double)k * U + a;
        double fU = (tU >= (double)N_INT) ? F_INF : eval_F(tU);
        double fL = eval_F(tL);
        double term = (bk_fact / (double)k) * (fU - fL);
        sum += term;
        if (k >= min_k && std::abs(term) <= 1e-16 * std::abs(sum)) {
            break;
        }
    }
    out = sign * sum;
    return std::isfinite(out);
}

static PyObject* integrate_batch(PyObject* self, PyObject* args) {
    PyObject *a_obj, *b_obj, *l_obj, *u_obj;
    if (!PyArg_ParseTuple(args, "OOOO", &a_obj, &b_obj, &l_obj, &u_obj)) {
        return nullptr;
    }
    PyObject* a_seq = PySequence_Fast(a_obj, "a");
    PyObject* b_seq = PySequence_Fast(b_obj, "b");
    PyObject* l_seq = PySequence_Fast(l_obj, "lower");
    PyObject* u_seq = PySequence_Fast(u_obj, "upper");
    if (!a_seq || !b_seq || !l_seq || !u_seq) {
        Py_XDECREF(a_seq); Py_XDECREF(b_seq); Py_XDECREF(l_seq); Py_XDECREF(u_seq);
        return nullptr;
    }
    Py_ssize_t n = PySequence_Fast_GET_SIZE(a_seq);
    PyObject** ai = PySequence_Fast_ITEMS(a_seq);
    PyObject** bi = PySequence_Fast_ITEMS(b_seq);
    PyObject** li = PySequence_Fast_ITEMS(l_seq);
    PyObject** ui = PySequence_Fast_ITEMS(u_seq);

    PyObject* out_list = PyList_New(n);
    if (!out_list) {
        Py_DECREF(a_seq); Py_DECREF(b_seq); Py_DECREF(l_seq); Py_DECREF(u_seq);
        return nullptr;
    }

    bool all_ok = true;
    for (Py_ssize_t i = 0; i < n; ++i) {
        double a = PyFloat_CheckExact(ai[i]) ? PyFloat_AS_DOUBLE(ai[i]) : PyFloat_AsDouble(ai[i]);
        double b = PyFloat_CheckExact(bi[i]) ? PyFloat_AS_DOUBLE(bi[i]) : PyFloat_AsDouble(bi[i]);
        double lo = PyFloat_CheckExact(li[i]) ? PyFloat_AS_DOUBLE(li[i]) : PyFloat_AsDouble(li[i]);
        double hi = PyFloat_CheckExact(ui[i]) ? PyFloat_AS_DOUBLE(ui[i]) : PyFloat_AsDouble(ui[i]);
        double val = 0.0;
        if (!integrate_one(a, b, lo, hi, val)) {
            all_ok = false;
            break;
        }
        PyList_SET_ITEM(out_list, i, PyFloat_FromDouble(val));
    }

    Py_DECREF(a_seq); Py_DECREF(b_seq); Py_DECREF(l_seq); Py_DECREF(u_seq);
    if (!all_ok) {
        Py_DECREF(out_list);
        Py_RETURN_NONE;
    }
    return out_list;
}

static PyMethodDef methods[] = {
    {"integrate_batch", integrate_batch, METH_VARARGS, "Integrate Wright Bessel elementwise"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_ew_int_ext", nullptr, -1, methods
};

PyMODINIT_FUNC PyInit__ew_int_ext(void) {
    init_tables();
    return PyModule_Create(&moduledef);
}
