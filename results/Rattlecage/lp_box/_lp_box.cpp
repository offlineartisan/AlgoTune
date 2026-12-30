#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

static inline double get_dbl(PyObject* o) {
    return PyFloat_CheckExact(o) ? PyFloat_AS_DOUBLE(o) : PyFloat_AsDouble(o);
}

// Fast AVX-512 friendly Bounded-Variable Revised Primal Simplex with explicit B^{-1}
// Problem: min c^T x  s.t.  A x + s = b,  0 <= x <= 1,  s >= 0
static PyObject* py_solve_lp_box(PyObject* self, PyObject* arg) {
    if (!PyDict_Check(arg)) {
        PyErr_SetString(PyExc_TypeError, "problem must be a dict");
        return nullptr;
    }
    PyObject* o_c = PyDict_GetItemString(arg, "c");
    PyObject* o_A = PyDict_GetItemString(arg, "A");
    PyObject* o_b = PyDict_GetItemString(arg, "b");
    if (!o_c || !o_A || !o_b) Py_RETURN_NONE;

    PyObject* fc = PySequence_Fast(o_c, "c");
    PyObject* fA = PySequence_Fast(o_A, "A");
    PyObject* fb = PySequence_Fast(o_b, "b");
    if (!fc || !fA || !fb) {
        Py_XDECREF(fc); Py_XDECREF(fA); Py_XDECREF(fb);
        return nullptr;
    }

    const int n = (int)PySequence_Fast_GET_SIZE(fc);
    const int m = (int)PySequence_Fast_GET_SIZE(fA);

    if (m == 0) {
        PyObject** ci = PySequence_Fast_ITEMS(fc);
        PyObject* sol = PyList_New(n);
        for (int j = 0; j < n; ++j) {
            double cj = get_dbl(ci[j]);
            PyList_SET_ITEM(sol, j, PyFloat_FromDouble(cj < 0.0 ? 1.0 : 0.0));
        }
        Py_DECREF(fc); Py_DECREF(fA); Py_DECREF(fb);
        PyObject* out = PyDict_New();
        PyDict_SetItemString(out, "solution", sol);
        Py_DECREF(sol);
        return out;
    }

    // For very large m, fallback to HiGHS
    if (m > 600 || n > 2000) {
        Py_DECREF(fc); Py_DECREF(fA); Py_DECREF(fb);
        Py_RETURN_NONE;
    }

    std::vector<double> c(n);
    std::vector<double> b(m);
    // Column-major A: A_col[j * m + i] = A[i][j]
    std::vector<double> A_col((size_t)n * (size_t)m);

    PyObject** ci = PySequence_Fast_ITEMS(fc);
    for (int j = 0; j < n; ++j) c[j] = get_dbl(ci[j]);

    PyObject** bi = PySequence_Fast_ITEMS(fb);
    bool all_b_nonneg = true;
    for (int i = 0; i < m; ++i) {
        double bv = get_dbl(bi[i]);
        b[i] = bv;
        if (bv < -1e-12) all_b_nonneg = false;
    }

    if (!all_b_nonneg) {
        Py_DECREF(fc); Py_DECREF(fA); Py_DECREF(fb);
        Py_RETURN_NONE; // fallback to HiGHS for Phase-I instances
    }

    PyObject** Arows = PySequence_Fast_ITEMS(fA);
    for (int i = 0; i < m; ++i) {
        PyObject* row = PyList_CheckExact(Arows[i]) ? Arows[i] : PySequence_Fast(Arows[i], "A row");
        if (!row) { Py_DECREF(fc); Py_DECREF(fA); Py_DECREF(fb); return nullptr; }
        PyObject** ritems = PyList_CheckExact(row) ? ((PyListObject*)row)->ob_item : PySequence_Fast_ITEMS(row);
        for (int j = 0; j < n; ++j) {
            A_col[(size_t)j * m + i] = get_dbl(ritems[j]);
        }
        if (row != Arows[i]) Py_DECREF(row);
    }
    Py_DECREF(fc); Py_DECREF(fA); Py_DECREF(fb);
    if (PyErr_Occurred()) return nullptr;

    // Total variables N = n + m (0..n-1 structural [0,1], n..n+m-1 slacks [0, +inf))
    const int N = n + m;
    std::vector<int> basis(m);
    std::vector<int> status(N, -1); // >=0: basic row; -1: at LB (0); -2: at UB (1)
    std::vector<double> xB(m);
    std::vector<double> Binv((size_t)m * m, 0.0);
    std::vector<double> pi(m, 0.0);
    std::vector<double> d(m, 0.0);

    for (int i = 0; i < m; ++i) {
        basis[i] = n + i;
        status[n + i] = i;
        xB[i] = (b[i] > 0.0) ? b[i] : 0.0;
        Binv[(size_t)i * m + i] = 1.0;
    }

    auto recompute_pi = [&]() {
        std::memset(pi.data(), 0, (size_t)m * sizeof(double));
        for (int i = 0; i < m; ++i) {
            int bv = basis[i];
            if (bv < n) {
                double cb = c[bv];
                if (cb != 0.0) {
                    const double* __restrict__ brow = Binv.data() + (size_t)i * m;
                    double* __restrict__ p = pi.data();
                    for (int k = 0; k < m; ++k) p[k] += cb * brow[k];
                }
            }
        }
    };

    const int max_iters = 4000;
    bool optimal = false;
    int iter = 0;
    int piv_since_recomp = 0;

    for (; iter < max_iters; ++iter) {
        // 1. Pricing: find entering variable with largest reduced cost violation
        int enter = -1;
        int enter_dir = 0; // +1 from LB, -1 from UB
        double best_viol = 1e-9;
        double enter_rc = 0.0;

        const double* __restrict__ p = pi.data();
        // Structural variables 0..n-1
        for (int j = 0; j < n; ++j) {
            int st = status[j];
            if (st >= 0) continue;
            const double* __restrict__ aj = A_col.data() + (size_t)j * m;
            double dot = 0.0;
            for (int k = 0; k < m; ++k) dot += p[k] * aj[k];
            double rc = c[j] - dot;
            if (st == -1) {
                if (-rc > best_viol) {
                    best_viol = -rc;
                    enter = j;
                    enter_dir = 1;
                    enter_rc = rc;
                }
            } else { // st == -2 (at UB)
                if (rc > best_viol) {
                    best_viol = rc;
                    enter = j;
                    enter_dir = -1;
                    enter_rc = rc;
                }
            }
        }
        // Slack variables n..n+m-1 (always non-basic at LB=0, c=0, a_s = e_k, rc = -pi[k])
        for (int k = 0; k < m; ++k) {
            if (status[n + k] >= 0) continue;
            double rc = -p[k];
            if (-rc > best_viol) {
                best_viol = -rc;
                enter = n + k;
                enter_dir = 1;
                enter_rc = rc;
            }
        }

        if (enter == -1) {
            optimal = true;
            break;
        }

        // 2. FTRAN: d = Binv * a_enter
        if (enter < n) {
            const double* __restrict__ ae = A_col.data() + (size_t)enter * m;
            for (int i = 0; i < m; ++i) {
                const double* __restrict__ brow = Binv.data() + (size_t)i * m;
                double s = 0.0;
                for (int k = 0; k < m; ++k) s += brow[k] * ae[k];
                d[i] = s;
            }
        } else {
            int col_idx = enter - n;
            for (int i = 0; i < m; ++i) {
                d[i] = Binv[(size_t)i * m + col_idx];
            }
        }

        // 3. Ratio test (Bounded-variable, with Harris two-pass for stability)
        double theta = (enter < n) ? 1.0 : std::numeric_limits<double>::infinity();
        int leave = (enter < n) ? -1 : -2; // -1 means bound flip on entering var
        bool leave_to_ub = false;
        const double dir_d = (double)enter_dir;
        constexpr double piv_tol = 1e-9;
        constexpr double feas_tol = 1e-9;

        // Pass 1: find tightest ratio with feasibility tolerance
        double theta_harris = theta;
        for (int i = 0; i < m; ++i) {
            double ui = dir_d * d[i];
            if (ui > piv_tol) {
                double r = (xB[i] + feas_tol) / ui;
                if (r < theta_harris) theta_harris = r;
            } else if (ui < -piv_tol && basis[i] < n) {
                double r = (1.0 - xB[i] + feas_tol) / (-ui);
                if (r < theta_harris) theta_harris = r;
            }
        }

        // Pass 2: among candidates achieving <= theta_harris, pick largest |ui| for pivot stability!
        double best_abs_u = 0.0;
        for (int i = 0; i < m; ++i) {
            double ui = dir_d * d[i];
            if (ui > piv_tol) {
                double r = xB[i] / ui;
                if (r <= theta_harris) {
                    if (ui > best_abs_u) {
                        best_abs_u = ui;
                        leave = i;
                        leave_to_ub = false;
                        theta = (r > 0.0) ? r : 0.0;
                    }
                }
            } else if (ui < -piv_tol && basis[i] < n) {
                double r = (1.0 - xB[i]) / (-ui);
                if (r <= theta_harris) {
                    if (-ui > best_abs_u) {
                        best_abs_u = -ui;
                        leave = i;
                        leave_to_ub = true;
                        theta = (r > 0.0) ? r : 0.0;
                    }
                }
            }
        }
        // Check if bound flip is strictly tighter than any pivot
        if (enter < n && 1.0 < theta) {
            leave = -1;
            theta = 1.0;
        }

        if (leave == -2) {
            // Unbounded or numerical issue -> fallback
            Py_RETURN_NONE;
        }

        // 4. Update primal & basis
        if (leave == -1) {
            // Bound flip on entering variable!
            for (int i = 0; i < m; ++i) {
                xB[i] -= dir_d * theta * d[i];
            }
            status[enter] = (enter_dir == 1) ? -2 : -1;
        } else {
            double piv = d[leave];
            if (std::abs(piv) < 1e-11) Py_RETURN_NONE;

            for (int i = 0; i < m; ++i) {
                if (i != leave) xB[i] -= dir_d * theta * d[i];
            }
            xB[leave] = (enter_dir == 1) ? theta : (1.0 - theta);

            int lv = basis[leave];
            status[lv] = leave_to_ub ? -2 : -1;
            status[enter] = leave;
            basis[leave] = enter;

            // Explicit Binv rank-1 Gauss-Jordan update
            double inv_piv = 1.0 / piv;
            double* __restrict__ prow = Binv.data() + (size_t)leave * m;
            for (int k = 0; k < m; ++k) prow[k] *= inv_piv;

            for (int i = 0; i < m; ++i) {
                if (i == leave) continue;
                double fac = d[i];
                if (fac == 0.0) continue;
                double* __restrict__ irow = Binv.data() + (size_t)i * m;
                for (int k = 0; k < m; ++k) {
                    irow[k] -= fac * prow[k];
                }
            }

            // Update dual prices pi += enter_rc * Binv_new[leave, :]
            if (++piv_since_recomp >= 64) {
                recompute_pi();
                piv_since_recomp = 0;
            } else {
                double* __restrict__ p_out = pi.data();
                for (int k = 0; k < m; ++k) {
                    p_out[k] += enter_rc * prow[k];
                }
            }
        }
    }

    if (!optimal) Py_RETURN_NONE;

    // Extract solution x and verify primal feasibility + strong duality certificate!
    std::vector<double> x(n, 0.0);
    for (int j = 0; j < n; ++j) {
        int st = status[j];
        if (st >= 0) {
            double v = xB[st];
            if (v < -1e-7 || v > 1.0 + 1e-7 || !std::isfinite(v)) Py_RETURN_NONE;
            if (v < 0.0) v = 0.0;
            else if (v > 1.0) v = 1.0;
            x[j] = v;
        } else if (st == -2) {
            x[j] = 1.0;
        }
    }

    // Recompute exact pi and check primal Ax <= b, dual feasibility, and duality gap!
    recompute_pi();
    double primal_obj = 0.0;
    for (int j = 0; j < n; ++j) primal_obj += c[j] * x[j];

    // Check Ax <= b + 1e-7
    std::vector<double> Ax(m, 0.0);
    for (int j = 0; j < n; ++j) {
        double xj = x[j];
        if (xj == 0.0) continue;
        const double* __restrict__ aj = A_col.data() + (size_t)j * m;
        for (int i = 0; i < m; ++i) Ax[i] += aj[i] * xj;
    }
    for (int i = 0; i < m; ++i) {
        if (Ax[i] > b[i] + 1e-7) Py_RETURN_NONE;
    }

    // Compute exact dual lower bound from y = min(pi, 0):
    // For min c^T x s.t. Ax <= b, 0 <= x <= 1, any y <= 0 gives valid dual LB:
    // L(y) = y^T b + sum_j min(0, c_j - y^T a_j)
    double dual_obj = 0.0;
    std::vector<double> y(m);
    for (int i = 0; i < m; ++i) {
        y[i] = (pi[i] < 0.0) ? pi[i] : 0.0;
        dual_obj += y[i] * b[i];
    }
    for (int j = 0; j < n; ++j) {
        const double* __restrict__ aj = A_col.data() + (size_t)j * m;
        double dot = 0.0;
        for (int i = 0; i < m; ++i) dot += y[i] * aj[i];
        double rc = c[j] - dot;
        if (rc < 0.0) dual_obj += rc;
    }
    if (std::abs(primal_obj - dual_obj) > 1e-7 * (1.0 + std::abs(primal_obj))) {
        Py_RETURN_NONE; // fallback to HiGHS
    }

    PyObject* sol_list = PyList_New(n);
    for (int j = 0; j < n; ++j) {
        PyList_SET_ITEM(sol_list, j, PyFloat_FromDouble(x[j]));
    }
    PyObject* out = PyDict_New();
    PyDict_SetItemString(out, "solution", sol_list);
    Py_DECREF(sol_list);
    return out;
}

static PyMethodDef Methods[] = {
    {"solve_lp_box", py_solve_lp_box, METH_O, "Fast AVX-512 bounded-variable revised simplex"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef mod = {
    PyModuleDef_HEAD_INIT, "_lp_box", nullptr, -1, Methods
};

} // namespace

PyMODINIT_FUNC PyInit__lp_box(void) {
    return PyModule_Create(&mod);
}
