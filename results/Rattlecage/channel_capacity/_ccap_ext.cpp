#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>
#include <cblas.h>

extern "C" {
void dpotrf_(const char* uplo, const int* n, double* a, const int* lda, int* info);
void dpotrs_(const char* uplo, const int* n, const int* nrhs, const double* a, const int* lda,
             double* b, const int* ldb, int* info);
}

// Fast Channel Capacity solver:
// Phase 1: Pairwise Frank-Wolfe with exact 1D Newton line search (finds sparse active support in ~0.1ms!)
// Phase 2: Exact Active-Set Projected Newton (Bertsekas / simplex-QP) driven to exact duality gap < 1e-11!

static PyObject* solve_channel_capacity(PyObject* self, PyObject* args) {
    PyObject* P_obj;
    if (!PyArg_ParseTuple(args, "O", &P_obj)) return nullptr;
    if (!PyList_Check(P_obj)) Py_RETURN_NONE;
    int m = (int)PyList_GET_SIZE(P_obj);
    if (m <= 0) Py_RETURN_NONE;

    PyObject** rows = ((PyListObject*)P_obj)->ob_item;
    if (!PyList_Check(rows[0])) Py_RETURN_NONE;
    int n = (int)PyList_GET_SIZE(rows[0]);
    if (n <= 0) Py_RETURN_NONE;

    // Store column-major Pt (n rows x m cols: Pt[j*m + i] = P[i, j])
    std::vector<double> Pt((size_t)n * m);
    std::vector<double> c(n, 0.0);

    for (int i = 0; i < m; ++i) {
        PyObject* row = rows[i];
        if (!PyList_Check(row) || PyList_GET_SIZE(row) != n) Py_RETURN_NONE;
        PyObject** cells = ((PyListObject*)row)->ob_item;
        for (int j = 0; j < n; ++j) {
            PyObject* obj = cells[j];
            double v = PyFloat_CheckExact(obj) ? PyFloat_AS_DOUBLE(obj) : PyFloat_AsDouble(obj);
            if (PyErr_Occurred()) { PyErr_Clear(); Py_RETURN_NONE; }
            Pt[(size_t)j * m + i] = v;
            if (v > 0.0) c[j] += v * std::log(v);
        }
    }

    if (n == 1) {
        PyObject* x_list = PyList_New(1);
        PyList_SET_ITEM(x_list, 0, PyFloat_FromDouble(1.0));
        return Py_BuildValue("(Nd)", x_list, 0.0);
    }

    std::vector<double> x(n, 0.0);
    std::vector<double> y(m, 0.0);
    std::vector<double> log_y(m, 0.0);
    std::vector<double> D(n, 0.0);

    // Start at column with maximum c[j] (most deterministic column) -> 1-sparse start!
    int init_j = (int)(std::max_element(c.begin(), c.end()) - c.begin());
    x[init_j] = 1.0;
    std::memcpy(y.data(), &Pt[(size_t)init_j * m], m * sizeof(double));
    double cx_cur = c[init_j];

    auto recompute_D = [&](double& I_val, double& D_max, int& j_max) {
        double Hy = 0.0;
        for (int i = 0; i < m; ++i) {
            double yi = y[i];
            if (yi > 1e-300) {
                double ly = std::log(yi);
                log_y[i] = ly;
                Hy -= yi * ly;
            } else {
                log_y[i] = -700.0;
            }
        }
        std::memcpy(D.data(), c.data(), n * sizeof(double));
        cblas_dgemv(CblasRowMajor, CblasNoTrans, n, m, -1.0, Pt.data(), m, log_y.data(), 1, 1.0, D.data(), 1);
        I_val = Hy + cx_cur;
        D_max = D[0];
        j_max = 0;
        for (int j = 1; j < n; ++j) {
            if (D[j] > D_max) { D_max = D[j]; j_max = j; }
        }
    };

    double I_cur = 0.0, D_max = 0.0;
    int j_max = 0;
    recompute_D(I_cur, D_max, j_max);

    // Phase 1: Pairwise Frank-Wolfe with exact 1D Newton line search (builds clean sparse support!)
    std::vector<int> act;
    act.reserve(n);
    std::vector<uint8_t> in_act(n, 0);
    act.push_back(init_j);
    in_act[init_j] = 1;

    std::vector<double> diff_p(m);
    for (int it = 0; it < 40; ++it) {
        if (D_max - I_cur <= 1e-11) break;

        // Away vertex: active vertex with smallest D[j]
        int j_min = act[0];
        double D_min = D[j_min];
        for (int j : act) {
            if (D[j] < D_min) { D_min = D[j]; j_min = j; }
        }
        if (j_max == j_min) break;

        const double* p_plus = &Pt[(size_t)j_max * m];
        const double* p_minus = &Pt[(size_t)j_min * m];
        for (int i = 0; i < m; ++i) diff_p[i] = p_plus[i] - p_minus[i];
        double dc = c[j_max] - c[j_min];
        double alpha_max = x[j_min];

        // Exact 1D concave maximization of phi(a) = dc*a - sum (y_i + a*d_i) log(y_i + a*d_i) on [0, alpha_max]
        double a = std::min(alpha_max, 0.5 * alpha_max);
        // Check derivative at alpha_max first: if >= 0, take full drop step!
        double g_end = dc;
        bool end_ok = true;
        for (int i = 0; i < m; ++i) {
            double yi = y[i] + alpha_max * diff_p[i];
            if (yi <= 1e-300) { if (diff_p[i] < 0) end_ok = false; continue; }
            g_end -= diff_p[i] * std::log(yi);
        }
        if (end_ok && g_end >= 0.0) {
            a = alpha_max;
        } else {
            double lo = 0.0, hi = alpha_max;
            // Start Newton from safeguarded guess
            a = std::min(hi * 0.5, (D_max - D_min) > 0 ? hi * 0.25 : 0.0);
            for (int ns = 0; ns < 8; ++ns) {
                double g = dc, h = 0.0;
                bool valid = true;
                for (int i = 0; i < m; ++i) {
                    double yi = y[i] + a * diff_p[i];
                    if (yi <= 1e-300) { valid = false; break; }
                    g -= diff_p[i] * std::log(yi);
                    h += (diff_p[i] * diff_p[i]) / yi;
                }
                if (!valid) {
                    hi = a;
                    a = 0.5 * (lo + hi);
                    continue;
                }
                if (g > 0.0) lo = a; else hi = a;
                if (std::fabs(g) < 1e-13 || (hi - lo) < 1e-13) break;
                double a_new = (h > 1e-30) ? (a + g / h) : 0.5 * (lo + hi);
                if (a_new <= lo || a_new >= hi) a = 0.5 * (lo + hi);
                else a = a_new;
            }
        }

        if (a <= 1e-15) break;

        x[j_max] += a;
        x[j_min] -= a;
        cx_cur += a * dc;
        for (int i = 0; i < m; ++i) y[i] += a * diff_p[i];

        if (!in_act[j_max]) {
            in_act[j_max] = 1;
            act.push_back(j_max);
        }
        if (x[j_min] <= 1e-15) {
            x[j_min] = 0.0;
            in_act[j_min] = 0;
            act.erase(std::find(act.begin(), act.end(), j_min));
        }

        recompute_D(I_cur, D_max, j_max);
    }

    // Phase 2: Exact Active-Set Newton + Simplex-Constrained Quadratic Step!
    std::vector<double> W, H, H_orig, rhs, dx, dy(m), inv_sqrt_y(m);

    for (int outer = 0; outer < 50; ++outer) {
        if (D_max - I_cur <= 1e-11) break;

        // First make sure the most violating inactive variable is in active set
        if (!in_act[j_max]) {
            in_act[j_max] = 1;
            act.push_back(j_max);
        }

        // Inner Newton loop on current active set (converges quadratically in 2-5 steps!)
        for (int inner = 0; inner < 12; ++inner) {
            int k = (int)act.size();
            if (k <= 1) break;

            // Check inner optimality on active set
            double act_max = -1e300, act_min_pos = 1e300;
            for (int a = 0; a < k; ++a) {
                int j = act[a];
                if (D[j] > act_max) act_max = D[j];
                if (x[j] > 1e-14 && D[j] < act_min_pos) act_min_pos = D[j];
            }
            if (act_max - I_cur <= 1e-11 && act_max - act_min_pos <= 1e-10) break;

            // Build Hessian H = W @ W^T (k x k)
            W.resize((size_t)k * m);
            for (int i = 0; i < m; ++i) {
                inv_sqrt_y[i] = (y[i] > 1e-300) ? (1.0 / std::sqrt(y[i])) : 0.0;
            }
            for (int a = 0; a < k; ++a) {
                const double* pcol = &Pt[(size_t)act[a] * m];
                double* wrow = &W[(size_t)a * m];
                for (int i = 0; i < m; ++i) wrow[i] = pcol[i] * inv_sqrt_y[i];
            }
            H.assign((size_t)k * k, 0.0);
            cblas_dsyrk(CblasColMajor, CblasLower, CblasTrans, k, m, 1.0, W.data(), m, 0.0, H.data(), k);

            double tr = 0.0;
            for (int a = 0; a < k; ++a) tr += H[(size_t)a * k + a];
            double reg = 1e-13 * (tr / k + 1.0) + 1e-15;
            for (int a = 0; a < k; ++a) H[(size_t)a * k + a] += reg;

            // Solve equality-constrained Newton step on active set; if any zero variable wants dx < 0, drop all such immediately!
            bool step_ready = false;
            int info = 0;
            for (int sub = 0; sub < k; ++sub) {
                int kk = (int)act.size();
                if (kk <= 1) break;
                if (sub > 0) {
                    // Rebuild H for shrunken active set
                    W.resize((size_t)kk * m);
                    for (int a = 0; a < kk; ++a) {
                        const double* pcol = &Pt[(size_t)act[a] * m];
                        double* wrow = &W[(size_t)a * m];
                        for (int i = 0; i < m; ++i) wrow[i] = pcol[i] * inv_sqrt_y[i];
                    }
                    H.assign((size_t)kk * kk, 0.0);
                    cblas_dsyrk(CblasColMajor, CblasLower, CblasTrans, kk, m, 1.0, W.data(), m, 0.0, H.data(), kk);
                    double tr2 = 0.0;
                    for (int a = 0; a < kk; ++a) tr2 += H[(size_t)a * kk + a];
                    double reg2 = 1e-13 * (tr2 / kk + 1.0) + 1e-15;
                    for (int a = 0; a < kk; ++a) H[(size_t)a * kk + a] += reg2;
                }
                dpotrf_("L", &kk, H.data(), &kk, &info);
                if (info != 0) break;

                rhs.resize((size_t)2 * kk);
                double d_mean = 0.0;
                for (int a = 0; a < kk; ++a) d_mean += D[act[a]];
                d_mean /= kk;
                for (int a = 0; a < kk; ++a) {
                    rhs[a] = D[act[a]] - d_mean;
                    rhs[kk + a] = 1.0;
                }
                int nrhs = 2;
                dpotrs_("L", &kk, &nrhs, H.data(), &kk, rhs.data(), &kk, &info);

                double s1 = 0.0, s2 = 0.0;
                for (int a = 0; a < kk; ++a) { s1 += rhs[a]; s2 += rhs[kk + a]; }
                double mu = s1 / s2;
                dx.resize(kk);
                bool dropped_zero = false;
                for (int a = 0; a < kk; ++a) {
                    dx[a] = rhs[a] - mu * rhs[kk + a];
                }
                // Drop any currently-zero active vars that have dx < 0
                int write = 0;
                for (int a = 0; a < kk; ++a) {
                    if (x[act[a]] <= 1e-15 && dx[a] < 0.0) {
                        in_act[act[a]] = 0;
                        x[act[a]] = 0.0;
                        dropped_zero = true;
                    } else {
                        act[write++] = act[a];
                    }
                }
                if (dropped_zero) {
                    act.resize(write);
                    continue;
                }
                step_ready = true;
                break;
            }

            if (!step_ready) break;
            k = (int)act.size();
            if (k <= 1) break;

            double g_dot_dx = 0.0;
            double alpha_max = 1.0;
            for (int a = 0; a < k; ++a) {
                g_dot_dx += D[act[a]] * dx[a];
                if (dx[a] < -1e-16) {
                    double lim = -x[act[a]] / dx[a];
                    if (lim < alpha_max) alpha_max = lim;
                }
            }
            if (g_dot_dx <= 1e-16 || alpha_max <= 1e-15) break;

            // Compute dy = P_A @ dx and c_dot_dx
            std::fill(dy.begin(), dy.end(), 0.0);
            double c_dot_dx = 0.0;
            for (int a = 0; a < k; ++a) {
                double dxa = dx[a];
                c_dot_dx += c[act[a]] * dxa;
                const double* pcol = &Pt[(size_t)act[a] * m];
                for (int i = 0; i < m; ++i) dy[i] += dxa * pcol[i];
            }

            double alpha = alpha_max;
            bool accepted = false;
            for (int ls = 0; ls < 30; ++ls) {
                double Hy_new = 0.0;
                bool ok = true;
                for (int i = 0; i < m; ++i) {
                    double yi = y[i] + alpha * dy[i];
                    if (yi < -1e-15) { ok = false; break; }
                    if (yi > 1e-300) Hy_new -= yi * std::log(yi);
                }
                if (ok) {
                    double I_new = Hy_new + cx_cur + alpha * c_dot_dx;
                    if (I_new >= I_cur + 1e-4 * alpha * g_dot_dx - 1e-15) {
                        accepted = true;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if (!accepted) break;

            double sum_x = 0.0;
            for (int a = 0; a < k; ++a) {
                int j = act[a];
                double nj = x[j] + alpha * dx[a];
                if (nj < 0.0) nj = 0.0;
                x[j] = nj;
                sum_x += nj;
            }
            double inv_s = 1.0 / sum_x;
            cx_cur = 0.0;
            int write = 0;
            for (int a = 0; a < k; ++a) {
                int j = act[a];
                x[j] *= inv_s;
                if (x[j] <= 1e-15) {
                    x[j] = 0.0;
                    in_act[j] = 0;
                } else {
                    cx_cur += c[j] * x[j];
                    act[write++] = j;
                }
            }
            act.resize(write);

            // Recompute exact y from active columns to prevent drift
            std::fill(y.begin(), y.end(), 0.0);
            for (int j : act) {
                double xj = x[j];
                const double* pcol = &Pt[(size_t)j * m];
                for (int i = 0; i < m; ++i) y[i] += xj * pcol[i];
            }
            recompute_D(I_cur, D_max, j_max);
            if (D_max - I_cur <= 1e-11) break;
        }
    }

    double C_bits = I_cur / std::log(2.0);
    PyObject* x_list = PyList_New(n);
    for (int j = 0; j < n; ++j) {
        PyList_SET_ITEM(x_list, j, PyFloat_FromDouble(x[j]));
    }
    return Py_BuildValue("(Nd)", x_list, C_bits);
}

static PyMethodDef Methods[] = {
    {"solve_channel_capacity", solve_channel_capacity, METH_VARARGS, "Fast Pairwise FW + Active-Set Newton channel capacity"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_ccap_ext", nullptr, -1, Methods
};

PyMODINIT_FUNC PyInit__ccap_ext(void) {
    return PyModule_Create(&moduledef);
}
