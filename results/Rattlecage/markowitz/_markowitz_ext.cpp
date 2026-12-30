#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

// Fast Cholesky factorization L L^T = A (lower triangle of n x n matrix stored row-major)
// Returns true if SPD, false if not positive definite
static bool cholesky_decomp(const double *A, double *L, int k) {
    for (int i = 0; i < k; ++i) {
        const double *Ai = A + (size_t)i * k;
        double *Li = L + (size_t)i * k;
        for (int j = 0; j < i; ++j) {
            const double *Lj = L + (size_t)j * k;
            double sum = Ai[j];
            for (int p = 0; p < j; ++p) sum -= Li[p] * Lj[p];
            Li[j] = sum / Lj[j];
        }
        double sum = Ai[i];
        for (int p = 0; p < i; ++p) sum -= Li[p] * Li[p];
        if (sum <= 1e-15) return false;
        Li[i] = std::sqrt(sum);
    }
    return true;
}

static void cholesky_solve(const double *L, const double *b, double *x, int k) {
    // Forward solve L y = b
    for (int i = 0; i < k; ++i) {
        const double *Li = L + (size_t)i * k;
        double sum = b[i];
        for (int j = 0; j < i; ++j) sum -= Li[j] * x[j];
        x[i] = sum / Li[i];
    }
    // Backward solve L^T x = y
    for (int i = k - 1; i >= 0; --i) {
        double sum = x[i];
        for (int j = i + 1; j < k; ++j) sum -= L[(size_t)j * k + i] * x[j];
        x[i] = sum / L[(size_t)i * k + i];
    }
}

static inline double py_to_double(PyObject *obj) {
    if (PyFloat_CheckExact(obj)) return PyFloat_AS_DOUBLE(obj);
    return PyFloat_AsDouble(obj);
}

static PyObject *solve_markowitz(PyObject *self, PyObject *args) {
    PyObject *mu_obj, *sigma_obj;
    double gamma;
    if (!PyArg_ParseTuple(args, "OOd", &mu_obj, &sigma_obj, &gamma)) {
        return NULL;
    }

    PyObject *mu_seq = PySequence_Fast(mu_obj, "mu must be a sequence");
    PyObject *sig_seq = PySequence_Fast(sigma_obj, "Sigma must be a sequence");
    if (!mu_seq || !sig_seq) {
        Py_XDECREF(mu_seq);
        Py_XDECREF(sig_seq);
        return NULL;
    }

    const int n = (int)PySequence_Fast_GET_SIZE(mu_seq);
    if (n == 0) {
        Py_DECREF(mu_seq);
        Py_DECREF(sig_seq);
        return PyList_New(0);
    }
    if (n == 1) {
        Py_DECREF(mu_seq);
        Py_DECREF(sig_seq);
        PyObject *res = PyList_New(1);
        PyList_SET_ITEM(res, 0, PyFloat_FromDouble(1.0));
        return res;
    }

    PyObject **mu_items = PySequence_Fast_ITEMS(mu_seq);
    PyObject **sig_rows = PySequence_Fast_ITEMS(sig_seq);

    std::vector<double> mu(n);
    for (int i = 0; i < n; ++i) {
        mu[i] = py_to_double(mu_items[i]);
    }
    if (PyErr_Occurred()) {
        Py_DECREF(mu_seq);
        Py_DECREF(sig_seq);
        return NULL;
    }

    // Handle gamma <= 0 edge case: put all weight on argmax(mu)
    if (gamma <= 0.0) {
        int best_i = 0;
        for (int i = 1; i < n; ++i) if (mu[i] > mu[best_i]) best_i = i;
        Py_DECREF(mu_seq);
        Py_DECREF(sig_seq);
        PyObject *res = PyList_New(n);
        for (int i = 0; i < n; ++i) PyList_SET_ITEM(res, i, PyFloat_FromDouble(i == best_i ? 1.0 : 0.0));
        return res;
    }

    const double two_gamma = 2.0 * gamma;

    // Fast path check: are rows exact Python lists of length n?
    bool fast_lists = true;
    for (int i = 0; i < n; ++i) {
        if (!PyList_CheckExact(sig_rows[i]) || PyList_GET_SIZE(sig_rows[i]) != n) {
            fast_lists = false;
            break;
        }
    }

    // Lazy row storage for H = 2*gamma*Sigma (only parse rows that enter active set S!)
    // Since Sigma is symmetric, row j of H equals column j of H.
    // We also spot-check symmetry on first 4 off-diagonal pairs; if asymmetric, parse full matrix.
    bool is_symmetric = true;
    if (fast_lists && n >= 4) {
        const int checks[4][2] = {{0, n - 1}, {1, n / 2}, {n / 3, (2 * n) / 3}, {0, 1}};
        for (int c = 0; c < 4; ++c) {
            int a = checks[c][0], b = checks[c][1];
            double v1 = py_to_double(PyList_GET_ITEM(sig_rows[a], b));
            double v2 = py_to_double(PyList_GET_ITEM(sig_rows[b], a));
            if (std::fabs(v1 - v2) > 1e-10 * (1.0 + std::fabs(v1))) {
                is_symmetric = false;
                break;
            }
        }
    } else if (!fast_lists) {
        is_symmetric = false;
    }

    std::vector<double> H_full;
    std::vector<std::vector<double>> H_rows;
    std::vector<uint8_t> row_loaded(n, 0);
    std::vector<double> diag_H(n);

    if (fast_lists && is_symmetric) {
        H_rows.resize(n);
        for (int i = 0; i < n; ++i) {
            diag_H[i] = two_gamma * py_to_double(PyList_GET_ITEM(sig_rows[i], i));
        }
    } else {
        H_full.resize((size_t)n * n);
        for (int i = 0; i < n; ++i) {
            PyObject *rseq = PySequence_Fast(sig_rows[i], "Sigma row must be sequence");
            if (!rseq) { Py_DECREF(mu_seq); Py_DECREF(sig_seq); return NULL; }
            PyObject **ritems = PySequence_Fast_ITEMS(rseq);
            double *dst = H_full.data() + (size_t)i * n;
            for (int j = 0; j < n; ++j) {
                dst[j] = py_to_double(ritems[j]);
            }
            Py_DECREF(rseq);
        }
        // Symmetrize H = gamma * (Sigma + Sigma^T)
        for (int i = 0; i < n; ++i) {
            diag_H[i] = two_gamma * H_full[(size_t)i * n + i];
            H_full[(size_t)i * n + i] = diag_H[i];
            for (int j = i + 1; j < n; ++j) {
                double val = gamma * (H_full[(size_t)i * n + j] + H_full[(size_t)j * n + i]);
                H_full[(size_t)i * n + j] = val;
                H_full[(size_t)j * n + i] = val;
            }
        }
    }

    auto get_H_row = [&](int idx) -> const double * {
        if (!H_full.empty()) {
            return H_full.data() + (size_t)idx * n;
        }
        if (!row_loaded[idx]) {
            H_rows[idx].resize(n);
            double *dst = H_rows[idx].data();
            PyObject **ritems = ((PyListObject *)sig_rows[idx])->ob_item;
            for (int j = 0; j < n; ++j) {
                dst[j] = two_gamma * py_to_double(ritems[j]);
            }
            row_loaded[idx] = 1;
        }
        return H_rows[idx].data();
    };

    // Active-Set Simplex QP:
    // min 0.5 w^T H w - mu^T w  s.t.  1^T w = 1, w >= 0
    // Start at best single asset: maximize mu[i] - 0.5 * H[i,i]
    int start_i = 0;
    double best_single = mu[0] - 0.5 * diag_H[0];
    for (int i = 1; i < n; ++i) {
        double v = mu[i] - 0.5 * diag_H[i];
        if (v > best_single) { best_single = v; start_i = i; }
    }

    std::vector<int> S;
    S.reserve(64);
    S.push_back(start_i);
    std::vector<uint8_t> in_S(n, 0);
    in_S[start_i] = 1;

    std::vector<double> w_cur(n, 0.0);
    w_cur[start_i] = 1.0;

    std::vector<double> H_sub, L_sub, mu_sub, ones_sub, u_sub, v_sub, w_star;
    std::vector<double> grad(n);

    bool converged = false;
    const int max_iters = 5 * n + 200;

    for (int iter = 0; iter < max_iters; ++iter) {
        int k = (int)S.size();
        H_sub.resize((size_t)k * k);
        L_sub.resize((size_t)k * k);
        mu_sub.resize(k);
        ones_sub.assign(k, 1.0);
        u_sub.resize(k);
        v_sub.resize(k);
        w_star.resize(k);

        for (int a = 0; a < k; ++a) {
            const double *row_a = get_H_row(S[a]);
            mu_sub[a] = mu[S[a]];
            for (int b = 0; b <= a; ++b) {
                double val = row_a[S[b]];
                H_sub[(size_t)a * k + b] = val;
                H_sub[(size_t)b * k + a] = val;
            }
        }

        if (!cholesky_decomp(H_sub.data(), L_sub.data(), k)) {
            // Try tiny Tikhonov jitter if nearly singular
            double tr = 0.0;
            for (int a = 0; a < k; ++a) tr += H_sub[(size_t)a * k + a];
            double reg = 1e-12 * std::max(1.0, tr / k);
            for (int a = 0; a < k; ++a) H_sub[(size_t)a * k + a] += reg;
            if (!cholesky_decomp(H_sub.data(), L_sub.data(), k)) {
                // Signal fallback
                break;
            }
        }

        cholesky_solve(L_sub.data(), mu_sub.data(), u_sub.data(), k);
        cholesky_solve(L_sub.data(), ones_sub.data(), v_sub.data(), k);

        double sum_u = 0.0, sum_v = 0.0;
        for (int a = 0; a < k; ++a) { sum_u += u_sub[a]; sum_v += v_sub[a]; }
        if (sum_v <= 1e-18) break;
        double nu = (sum_u - 1.0) / sum_v;

        double min_ws = 1e30;
        for (int a = 0; a < k; ++a) {
            w_star[a] = u_sub[a] - nu * v_sub[a];
            if (w_star[a] < min_ws) min_ws = w_star[a];
        }

        if (min_ws < -1e-13) {
            // Move along segment from w_cur to w_star until hitting w_j = 0
            double alpha = 1.0;
            int drop_pos = -1;
            for (int a = 0; a < k; ++a) {
                if (w_star[a] < 0.0) {
                    double wc = w_cur[S[a]];
                    double denom = wc - w_star[a];
                    double ratio = (denom > 0.0) ? (wc / denom) : 0.0;
                    if (ratio < alpha || drop_pos == -1) {
                        alpha = ratio;
                        drop_pos = a;
                    }
                }
            }
            if (drop_pos == -1) break;
            double sum_w = 0.0;
            for (int a = 0; a < k; ++a) {
                double nv = w_cur[S[a]] + alpha * (w_star[a] - w_cur[S[a]]);
                if (nv < 0.0) nv = 0.0;
                w_cur[S[a]] = nv;
                sum_w += nv;
            }
            int drop_idx = S[drop_pos];
            w_cur[drop_idx] = 0.0;
            in_S[drop_idx] = 0;
            S[drop_pos] = S.back();
            S.pop_back();
            if (sum_w > 0.0) {
                double inv_s = 1.0 / sum_w;
                for (int idx : S) w_cur[idx] *= inv_s;
            }
            continue;
        }

        // w_star is feasible on S! Update w_cur
        double sum_w = 0.0;
        for (int a = 0; a < k; ++a) {
            double nv = w_star[a] > 0.0 ? w_star[a] : 0.0;
            w_cur[S[a]] = nv;
            sum_w += nv;
        }
        if (sum_w > 0.0) {
            double inv_s = 1.0 / sum_w;
            for (int idx : S) w_cur[idx] *= inv_s;
        }

        // Compute full gradient g = H[:, S] w_S - mu
        for (int i = 0; i < n; ++i) grad[i] = -mu[i];
        for (int a = 0; a < k; ++a) {
            double wa = w_cur[S[a]];
            if (wa == 0.0) continue;
            const double *row_a = get_H_row(S[a]);
            for (int i = 0; i < n; ++i) {
                grad[i] += wa * row_a[i];
            }
        }

        // Exact Frank-Wolfe duality gap: w^T g - min_i g_i
        double wg = 0.0;
        for (int a = 0; a < k; ++a) wg += w_cur[S[a]] * grad[S[a]];

        int best_add = -1;
        double min_g = 1e30;
        for (int i = 0; i < n; ++i) {
            if (!in_S[i] && grad[i] < min_g) {
                min_g = grad[i];
                best_add = i;
            }
        }

        if (best_add == -1 || (wg - min_g) <= 1e-10) {
            converged = true;
            break;
        }

        // Add most violating variable to active set S
        in_S[best_add] = 1;
        S.push_back(best_add);
    }

    Py_DECREF(mu_seq);
    Py_DECREF(sig_seq);

    if (!converged) {
        Py_RETURN_NONE;
    }

    PyObject *res = PyList_New(n);
    if (!res) return NULL;
    for (int i = 0; i < n; ++i) {
        PyList_SET_ITEM(res, i, PyFloat_FromDouble(w_cur[i]));
    }
    return res;
}

static PyMethodDef MarkowitzMethods[] = {
    {"solve_markowitz", solve_markowitz, METH_VARARGS, "Fast lazy active-set simplex QP for Markowitz"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef markowitzmodule = {
    PyModuleDef_HEAD_INIT,
    "_markowitz_ext",
    NULL,
    -1,
    MarkowitzMethods
};

PyMODINIT_FUNC PyInit__markowitz_ext(void) {
    return PyModule_Create(&markowitzmodule);
}
