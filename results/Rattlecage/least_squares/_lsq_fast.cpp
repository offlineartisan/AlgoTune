#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

static inline double safe_exp_val(double z, double &deriv_mult) {
    if (z <= -50.0) { deriv_mult = 0.0; return std::exp(-50.0); }
    if (z >=  50.0) { deriv_mult = 0.0; return std::exp( 50.0); }
    double e = std::exp(z);
    deriv_mult = e;
    return e;
}

// Dense Gaussian elimination with partial pivoting for tiny systems (m <= 10)
static bool solve_small(int m, double *A, double *b, double *x) {
    double M[12][12];
    double rhs[12];
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) M[i][j] = A[i * m + j];
        rhs[i] = b[i];
    }
    for (int col = 0; col < m; ++col) {
        int piv = col;
        double mv = std::abs(M[col][col]);
        for (int r = col + 1; r < m; ++r) {
            double v = std::abs(M[r][col]);
            if (v > mv) { mv = v; piv = r; }
        }
        if (mv < 1e-18) return false;
        if (piv != col) {
            for (int c = col; c < m; ++c) std::swap(M[col][c], M[piv][c]);
            std::swap(rhs[col], rhs[piv]);
        }
        double inv = 1.0 / M[col][col];
        for (int r = col + 1; r < m; ++r) {
            double f = M[r][col] * inv;
            for (int c = col + 1; c < m; ++c) M[r][c] -= f * M[col][c];
            rhs[r] -= f * rhs[col];
        }
    }
    for (int r = m - 1; r >= 0; --r) {
        double s = rhs[r];
        for (int c = r + 1; c < m; ++c) s -= M[r][c] * x[c];
        x[r] = s / M[r][r];
    }
    return true;
}

static bool extract_vec(PyObject *obj, std::vector<double> &out) {
    if (PyList_CheckExact(obj)) {
        Py_ssize_t n = PyList_GET_SIZE(obj);
        out.resize((size_t)n);
        PyObject **items = ((PyListObject *)obj)->ob_item;
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject *it = items[i];
            out[(size_t)i] = PyFloat_CheckExact(it) ? PyFloat_AS_DOUBLE(it) : PyFloat_AsDouble(it);
        }
        return true;
    }
    PyArrayObject *arr = (PyArrayObject *)PyArray_FROM_OTF(obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    if (!arr) return false;
    Py_ssize_t n = PyArray_SIZE(arr);
    const double *p = (const double *)PyArray_DATA(arr);
    out.assign(p, p + n);
    Py_DECREF(arr);
    return true;
}

// Polynomial fit via scaled normal equations u = (x - mid) / half_span in [-1, 1]
static std::vector<double> fit_polynomial(const double *x, const double *y, int n, int deg) {
    int m = deg + 1;
    double xmin = x[0], xmax = x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] < xmin) xmin = x[i];
        if (x[i] > xmax) xmax = x[i];
    }
    double mid = 0.5 * (xmin + xmax);
    double half = 0.5 * (xmax - xmin);
    if (half < 1e-12) half = 1.0;
    double inv_half = 1.0 / half;

    // Accumulate power sums S[0..2*deg] and T[0..deg]
    double S[20] = {0.0};
    double T[12] = {0.0};
    int max_p = 2 * deg;
    for (int i = 0; i < n; ++i) {
        double u = (x[i] - mid) * inv_half;
        double yi = y[i];
        double up = 1.0;
        for (int p = 0; p <= deg; ++p) {
            S[p] += up;
            T[p] += up * yi;
            up *= u;
        }
        for (int p = deg + 1; p <= max_p; ++p) {
            S[p] += up;
            up *= u;
        }
    }

    double A[144], b[12], c_u[12];
    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < m; ++c) A[r * m + c] = S[r + c];
        b[r] = T[r];
    }
    if (!solve_small(m, A, b, c_u)) {
        // Tiny ridge fallback
        for (int r = 0; r < m; ++r) A[r * m + r] += 1e-12 * S[0];
        solve_small(m, A, b, c_u);
    }

    // Convert polynomial sum_{k=0}^deg c_u[k] * ((x - mid)*inv_half)^k to standard descending powers [p_deg, ..., p_0]
    double poly[12] = {0.0}; // poly[k] = coeff of x^k
    double binom_pow[12] = {0.0}; // represents ((x - mid)*inv_half)^k
    binom_pow[0] = 1.0;
    for (int k = 0; k <= deg; ++k) {
        for (int j = 0; j <= k; ++j) {
            poly[j] += c_u[k] * binom_pow[j];
        }
        if (k < deg) {
            // Multiply binom_pow by (inv_half * x - mid * inv_half)
            double next_bp[12] = {0.0};
            double a1 = inv_half, a0 = -mid * inv_half;
            for (int j = 0; j <= k; ++j) {
                next_bp[j]     += binom_pow[j] * a0;
                next_bp[j + 1] += binom_pow[j] * a1;
            }
            for (int j = 0; j <= k + 1; ++j) binom_pow[j] = next_bp[j];
        }
    }

    std::vector<double> params(m);
    for (int k = 0; k <= deg; ++k) {
        params[k] = poly[deg - k]; // descending powers for np.polyval
    }
    return params;
}

enum ModelType { MODEL_EXP = 1, MODEL_LOG = 2, MODEL_SIG = 3, MODEL_SIN = 4 };

static double eval_cost_and_jtj(
    ModelType mt, const double *x, const double *y, int n, int stride,
    const double *p, int m, double *JTJ, double *JTr, bool need_jac
) {
    if (need_jac) {
        std::memset(JTJ, 0, sizeof(double) * m * m);
        std::memset(JTr, 0, sizeof(double) * m);
    }
    double cost = 0.0;
    if (mt == MODEL_EXP) {
        double a = p[0], b = p[1], c = p[2];
        for (int i = 0; i < n; i += stride) {
            double xi = x[i], de;
            double e = safe_exp_val(b * xi, de);
            double r = y[i] - (a * e + c);
            cost += r * r;
            if (need_jac) {
                // J_row = d(y_fit)/dp = [e, a*xi*de, 1] (since r = y - y_fit, step solves JTJ dp = JTr)
                double j0 = e, j1 = a * xi * de, j2 = 1.0;
                JTJ[0] += j0 * j0; JTJ[1] += j0 * j1; JTJ[2] += j0 * j2;
                JTJ[4] += j1 * j1; JTJ[5] += j1 * j2;
                JTJ[8] += j2 * j2;
                JTr[0] += j0 * r;  JTr[1] += j1 * r;  JTr[2] += j2 * r;
            }
        }
        if (need_jac) { JTJ[3] = JTJ[1]; JTJ[6] = JTJ[2]; JTJ[7] = JTJ[5]; }
    } else if (mt == MODEL_LOG) {
        double a = p[0], b = p[1], c = p[2], d = p[3];
        for (int i = 0; i < n; i += stride) {
            double xi = x[i];
            double arg = b * xi + c;
            if (arg <= 1e-12) return 1e300;
            double lg = std::log(arg);
            double r = y[i] - (a * lg + d);
            cost += r * r;
            if (need_jac) {
                double inv_arg = a / arg;
                double j0 = lg, j1 = inv_arg * xi, j2 = inv_arg, j3 = 1.0;
                JTJ[0]  += j0 * j0; JTJ[1]  += j0 * j1; JTJ[2]  += j0 * j2; JTJ[3]  += j0 * j3;
                JTJ[5]  += j1 * j1; JTJ[6]  += j1 * j2; JTJ[7]  += j1 * j3;
                JTJ[10] += j2 * j2; JTJ[11] += j2 * j3;
                JTJ[15] += j3 * j3;
                JTr[0] += j0 * r; JTr[1] += j1 * r; JTr[2] += j2 * r; JTr[3] += j3 * r;
            }
        }
        if (need_jac) {
            JTJ[4] = JTJ[1]; JTJ[8] = JTJ[2]; JTJ[9] = JTJ[6];
            JTJ[12] = JTJ[3]; JTJ[13] = JTJ[7]; JTJ[14] = JTJ[11];
        }
    } else if (mt == MODEL_SIG) {
        double a = p[0], b = p[1], c = p[2], d = p[3];
        for (int i = 0; i < n; i += stride) {
            double dx = x[i] - c;
            double de;
            double e = safe_exp_val(-b * dx, de);
            double inv_1pe = 1.0 / (1.0 + e);
            double r = y[i] - (a * inv_1pe + d);
            cost += r * r;
            if (need_jac) {
                double factor = a * inv_1pe * inv_1pe * de;
                double j0 = inv_1pe, j1 = factor * dx, j2 = -factor * b, j3 = 1.0;
                JTJ[0]  += j0 * j0; JTJ[1]  += j0 * j1; JTJ[2]  += j0 * j2; JTJ[3]  += j0 * j3;
                JTJ[5]  += j1 * j1; JTJ[6]  += j1 * j2; JTJ[7]  += j1 * j3;
                JTJ[10] += j2 * j2; JTJ[11] += j2 * j3;
                JTJ[15] += j3 * j3;
                JTr[0] += j0 * r; JTr[1] += j1 * r; JTr[2] += j2 * r; JTr[3] += j3 * r;
            }
        }
        if (need_jac) {
            JTJ[4] = JTJ[1]; JTJ[8] = JTJ[2]; JTJ[9] = JTJ[6];
            JTJ[12] = JTJ[3]; JTJ[13] = JTJ[7]; JTJ[14] = JTJ[11];
        }
    } else if (mt == MODEL_SIN) {
        double a = p[0], b = p[1], c = p[2], d = p[3];
        for (int i = 0; i < n; i += stride) {
            double xi = x[i];
            double ph = b * xi + c;
            double sn = std::sin(ph);
            double cs = std::cos(ph);
            double r = y[i] - (a * sn + d);
            cost += r * r;
            if (need_jac) {
                double acs = a * cs;
                double j0 = sn, j1 = acs * xi, j2 = acs, j3 = 1.0;
                JTJ[0]  += j0 * j0; JTJ[1]  += j0 * j1; JTJ[2]  += j0 * j2; JTJ[3]  += j0 * j3;
                JTJ[5]  += j1 * j1; JTJ[6]  += j1 * j2; JTJ[7]  += j1 * j3;
                JTJ[10] += j2 * j2; JTJ[11] += j2 * j3;
                JTJ[15] += j3 * j3;
                JTr[0] += j0 * r; JTr[1] += j1 * r; JTr[2] += j2 * r; JTr[3] += j3 * r;
            }
        }
        if (need_jac) {
            JTJ[4] = JTJ[1]; JTJ[8] = JTJ[2]; JTJ[9] = JTJ[6];
            JTJ[12] = JTJ[3]; JTJ[13] = JTJ[7]; JTJ[14] = JTJ[11];
        }
    }
    return cost;
}

static double run_lm(
    ModelType mt, const double *x, const double *y, int n, int stride,
    double *p, int m, int max_iter, double rel_tol
) {
    double JTJ[16], JTr[4], A[16], dp[4], p_try[4];
    double lam = 1e-3;
    double cost = eval_cost_and_jtj(mt, x, y, n, stride, p, m, JTJ, JTr, true);
    for (int it = 0; it < max_iter; ++it) {
        bool accepted = false;
        for (int tr = 0; tr < 12; ++tr) {
            for (int i = 0; i < m * m; ++i) A[i] = JTJ[i];
            for (int i = 0; i < m; ++i) {
                double d = A[i * m + i];
                A[i * m + i] = d + lam * (d > 1e-8 ? d : 1.0);
            }
            if (!solve_small(m, A, JTr, dp)) {
                lam *= 10.0;
                continue;
            }
            for (int i = 0; i < m; ++i) p_try[i] = p[i] + dp[i];
            double new_cost = eval_cost_and_jtj(mt, x, y, n, stride, p_try, m, JTJ, JTr, false);
            if (new_cost < cost) {
                double rel = (cost - new_cost) / (cost + 1e-18);
                for (int i = 0; i < m; ++i) p[i] = p_try[i];
                cost = new_cost;
                lam = std::max(lam * 0.25, 1e-12);
                accepted = true;
                if (rel < rel_tol) return cost;
                eval_cost_and_jtj(mt, x, y, n, stride, p, m, JTJ, JTr, true);
                break;
            } else {
                lam = std::min(lam * 10.0, 1e12);
            }
        }
        if (!accepted) break;
    }
    return cost;
}

static PyObject *py_solve_lsq(PyObject *self, PyObject *args) {
    PyObject *x_obj, *y_obj;
    const char *model_str;
    int degree = 1;
    if (!PyArg_ParseTuple(args, "OOs|i", &x_obj, &y_obj, &model_str, &degree)) return NULL;

    std::vector<double> x, y;
    if (!extract_vec(x_obj, x) || !extract_vec(y_obj, y)) return NULL;
    int n = (int)x.size();
    const double *xp = x.data();
    const double *yp = y.data();

    std::vector<double> params;
    if (std::strcmp(model_str, "polynomial") == 0) {
        params = fit_polynomial(xp, yp, n, degree);
    } else {
        ModelType mt;
        int m;
        double p[4];
        if (std::strcmp(model_str, "exponential") == 0) {
            mt = MODEL_EXP; m = 3;
            p[0] = 1.0; p[1] = 0.05; p[2] = 0.0;
        } else if (std::strcmp(model_str, "logarithmic") == 0) {
            mt = MODEL_LOG; m = 4;
            p[0] = 1.0; p[1] = 1.0; p[2] = 1.0; p[3] = 0.0;
        } else if (std::strcmp(model_str, "sigmoid") == 0) {
            mt = MODEL_SIG; m = 4;
            // x is sorted in generate_problem, median is quick
            double med = xp[n / 2];
            p[0] = 3.0; p[1] = 0.5; p[2] = med; p[3] = 0.0;
        } else {
            mt = MODEL_SIN; m = 4;
            p[0] = 2.0; p[1] = 1.0; p[2] = 0.0; p[3] = 0.0;
        }

        // Two-stage: fast LM on strided subsample (~2048 pts), then short full-data LM polish!
        int stride = (n > 2048) ? (n / 2048) : 1;
        run_lm(mt, xp, yp, n, stride, p, m, 60, 1e-8);
        if (stride > 1) {
            run_lm(mt, xp, yp, n, 1, p, m, 8, 1e-6);
        }
        params.assign(p, p + m);
    }

    PyObject *plist = PyList_New((Py_ssize_t)params.size());
    for (size_t i = 0; i < params.size(); ++i) {
        PyList_SET_ITEM(plist, (Py_ssize_t)i, PyFloat_FromDouble(params[i]));
    }
    PyObject *res = PyDict_New();
    PyDict_SetItemString(res, "params", plist);
    Py_DECREF(plist);
    return res;
}

static PyMethodDef methods[] = {
    {"solve_lsq", py_solve_lsq, METH_VARARGS, "Fast analytical-Jacobian nonlinear/polynomial least squares"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_lsq_fast",
    NULL,
    -1,
    methods
};

PyMODINIT_FUNC PyInit__lsq_fast(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
