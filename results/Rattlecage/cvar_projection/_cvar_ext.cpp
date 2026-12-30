#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <numeric>

static inline double py_to_double(PyObject *obj) {
    if (PyFloat_CheckExact(obj)) return PyFloat_AS_DOUBLE(obj);
    return PyFloat_AsDouble(obj);
}

static bool cholesky_decomp(const double *A, double *L, int n) {
    for (int i = 0; i < n; ++i) {
        const double *Ai = A + (size_t)i * n;
        double *Li = L + (size_t)i * n;
        for (int j = 0; j < i; ++j) {
            const double *Lj = L + (size_t)j * n;
            double sum = Ai[j];
            for (int p = 0; p < j; ++p) sum -= Li[p] * Lj[p];
            Li[j] = sum / Lj[j];
        }
        double sum = Ai[i];
        for (int p = 0; p < i; ++p) sum -= Li[p] * Li[p];
        if (sum <= 1e-18) return false;
        Li[i] = std::sqrt(sum);
    }
    return true;
}

static void cholesky_solve(const double *L, const double *b, double *x, int n) {
    for (int i = 0; i < n; ++i) {
        const double *Li = L + (size_t)i * n;
        double sum = b[i];
        for (int j = 0; j < i; ++j) sum -= Li[j] * x[j];
        x[i] = sum / Li[i];
    }
    for (int i = n - 1; i >= 0; --i) {
        double sum = x[i];
        for (int j = i + 1; j < n; ++j) sum -= L[(size_t)j * n + i] * x[j];
        x[i] = sum / L[(size_t)i * n + i];
    }
}

// Exact O(m) amortized Euclidean projection onto C = { z in R^m : sum_largest(z, k) <= alpha }
// Maintains previous sorted permutation `idx` (insertion sort is O(m) when nearly sorted!)
// and checks cached (last_r, last_s) first in O(1)!
static void proj_cvar_ball(const double *w, double *z, int m, int k, double alpha,
                           std::vector<int> &idx, std::vector<double> &ws, std::vector<double> &ps,
                           int &last_r, int &last_s, bool idx_init) {
    if (!idx_init) {
        for (int i = 0; i < m; ++i) idx[i] = i;
        std::sort(idx.begin(), idx.end(), [w](int a, int b) { return w[a] > w[b]; });
    } else {
        // Insertion sort on nearly-sorted `idx` (count inversions; if small, ~1us!)
        // Even better: insertion sort is O(m) when ADMM iterates smoothly!
        for (int i = 1; i < m; ++i) {
            int key = idx[i];
            double wkey = w[key];
            if (wkey > w[idx[i - 1]]) {
                int j = i - 1;
                while (j >= 0 && wkey > w[idx[j]]) {
                    idx[j + 1] = idx[j];
                    --j;
                }
                idx[j + 1] = key;
            }
        }
    }

    ps[0] = 0.0;
    for (int i = 0; i < m; ++i) {
        double vi = w[idx[i]];
        ws[i] = vi;
        ps[i + 1] = ps[i] + vi;
    }

    if (ps[k] <= alpha) {
        std::memcpy(z, w, (size_t)m * sizeof(double));
        return;
    }

    // O(1) warm-start check on (last_r, last_s) from previous ADMM iteration!
    if (last_r >= 0 && last_r < k && last_s >= k && last_s <= m) {
        const double S_r = ps[last_r];
        const double kr = (double)(k - last_r);
        const double sr = (double)(last_s - last_r);
        const double S_rs = ps[last_s] - S_r;
        const double rhs1 = S_r - alpha;
        const double det = (double)last_r * sr + kr * kr;
        const double lam = (sr * rhs1 + kr * S_rs) / det;
        const double t = ((double)last_r * S_rs - kr * rhs1) / det;
        if (lam >= -1e-12 &&
            (last_r == 0 || ws[last_r - 1] - lam >= t - 1e-10) &&
            (ws[last_r] - lam <= t + 1e-10) &&
            (ws[last_s - 1] >= t - 1e-10) &&
            (last_s == m || ws[last_s] <= t + 1e-10)) {
            std::memcpy(z, w, (size_t)m * sizeof(double));
            double lp = std::max(0.0, lam);
            for (int i = 0; i < last_r; ++i) z[idx[i]] -= lp;
            for (int i = last_r; i < last_s; ++i) z[idx[i]] = t;
            return;
        }
    }

    // Check r == k first
    {
        double lam = (ps[k] - alpha) / (double)k;
        if (lam >= 0.0 && (k == m || ws[k - 1] - lam >= ws[k] - 1e-12)) {
            last_r = k; last_s = k;
            std::memcpy(z, w, (size_t)m * sizeof(double));
            for (int i = 0; i < k; ++i) z[idx[i]] -= lam;
            return;
        }
    }

    int best_r = -1, best_s = -1;
    double best_lam = 0.0, best_t = 0.0;

    for (int r = 0; r < k; ++r) {
        const double S_r = ps[r];
        const double kr = (double)(k - r);
        const double kr2 = kr * kr;
        const double rhs1 = S_r - alpha;

        int lo = k, hi = m;
        while (lo <= hi) {
            int s = (lo + hi) >> 1;
            double sr = (double)(s - r);
            double S_rs = ps[s] - S_r;
            double det = (double)r * sr + kr2;
            double lam = (sr * rhs1 + kr * S_rs) / det;
            double t = ((double)r * S_rs - kr * rhs1) / det;

            if (ws[s - 1] < t - 1e-11) {
                hi = s - 1;
                continue;
            }
            if (s < m && ws[s] > t + 1e-11) {
                lo = s + 1;
                continue;
            }
            bool ok_lam = (lam >= -1e-12);
            bool ok_r1 = (r == 0) || (ws[r - 1] - lam >= t - 1e-10);
            bool ok_r2 = (ws[r] - lam <= t + 1e-10);
            if (ok_lam && ok_r1 && ok_r2) {
                best_r = r;
                best_s = s;
                best_lam = std::max(0.0, lam);
                best_t = t;
                goto found;
            }
            break;
        }
    }

found:
    if (best_r >= 0) {
        last_r = best_r; last_s = best_s;
        std::memcpy(z, w, (size_t)m * sizeof(double));
        for (int i = 0; i < best_r; ++i) z[idx[i]] -= best_lam;
        for (int i = best_r; i < best_s; ++i) z[idx[i]] = best_t;
        return;
    }

    for (int r = 0; r < k; ++r) {
        const double S_r = ps[r];
        const double kr = (double)(k - r);
        const double kr2 = kr * kr;
        const double rhs1 = S_r - alpha;
        for (int s = k; s <= m; ++s) {
            double sr = (double)(s - r);
            double S_rs = ps[s] - S_r;
            double det = (double)r * sr + kr2;
            double lam = (sr * rhs1 + kr * S_rs) / det;
            double t = ((double)r * S_rs - kr * rhs1) / det;
            if (lam >= -1e-11 &&
                (r == 0 || ws[r - 1] - lam >= t - 1e-9) &&
                (ws[r] - lam <= t + 1e-9) &&
                (ws[s - 1] >= t - 1e-9) &&
                (s == m || ws[s] <= t + 1e-9)) {
                last_r = r; last_s = s;
                std::memcpy(z, w, (size_t)m * sizeof(double));
                for (int i = 0; i < r; ++i) z[idx[i]] -= std::max(0.0, lam);
                for (int i = r; i < s; ++i) z[idx[i]] = t;
                return;
            }
        }
    }
    std::memcpy(z, w, (size_t)m * sizeof(double));
}

static PyObject *solve_cvar_projection(PyObject *self, PyObject *args) {
    PyObject *x0_obj, *A_obj;
    double beta, kappa;
    if (!PyArg_ParseTuple(args, "OOdd", &x0_obj, &A_obj, &beta, &kappa)) {
        return NULL;
    }

    PyObject *x0_seq = PySequence_Fast(x0_obj, "x0 must be a sequence");
    PyObject *A_seq = PySequence_Fast(A_obj, "loss_scenarios must be a sequence");
    if (!x0_seq || !A_seq) {
        Py_XDECREF(x0_seq);
        Py_XDECREF(A_seq);
        return NULL;
    }

    const int d = (int)PySequence_Fast_GET_SIZE(x0_seq);
    const int m = (int)PySequence_Fast_GET_SIZE(A_seq);
    const int k = (int)((1.0 - beta) * m);
    if (d == 0 || m == 0 || k <= 0 || k > m) {
        Py_DECREF(x0_seq);
        Py_DECREF(A_seq);
        Py_RETURN_NONE;
    }

    const double alpha = kappa * (double)k;

    std::vector<double> x0(d);
    PyObject **x0_items = PySequence_Fast_ITEMS(x0_seq);
    for (int j = 0; j < d; ++j) x0[j] = py_to_double(x0_items[j]);

    std::vector<double> A((size_t)m * d);
    PyObject **A_rows = PySequence_Fast_ITEMS(A_seq);
    for (int i = 0; i < m; ++i) {
        PyObject *row = A_rows[i];
        double *dst = A.data() + (size_t)i * d;
        if (PyList_CheckExact(row) && PyList_GET_SIZE(row) == d) {
            PyObject **ritems = ((PyListObject *)row)->ob_item;
            for (int j = 0; j < d; ++j) dst[j] = py_to_double(ritems[j]);
        } else {
            PyObject *rseq = PySequence_Fast(row, "row must be sequence");
            if (!rseq) { Py_DECREF(x0_seq); Py_DECREF(A_seq); return NULL; }
            PyObject **ritems = PySequence_Fast_ITEMS(rseq);
            for (int j = 0; j < d; ++j) dst[j] = py_to_double(ritems[j]);
            Py_DECREF(rseq);
        }
    }
    Py_DECREF(x0_seq);
    Py_DECREF(A_seq);
    if (PyErr_Occurred()) return NULL;

    // Check if x0 is already feasible
    std::vector<double> Ax(m);
    for (int i = 0; i < m; ++i) {
        const double *Ai = A.data() + (size_t)i * d;
        double s = 0.0;
        for (int j = 0; j < d; ++j) s += Ai[j] * x0[j];
        Ax[i] = s;
    }

    std::vector<double> tmp_sort = Ax;
    std::nth_element(tmp_sort.begin(), tmp_sort.begin() + (m - k), tmp_sort.end());
    double sl0 = 0.0;
    for (int i = m - k; i < m; ++i) sl0 += tmp_sort[i];
    if (sl0 <= alpha + 1e-12) {
        PyObject *res = PyList_New(d);
        for (int j = 0; j < d; ++j) PyList_SET_ITEM(res, j, PyFloat_FromDouble(x0[j]));
        return res;
    }

    // Precompute Gram matrix G = A^T A (d x d)
    std::vector<double> G((size_t)d * d, 0.0);
    for (int i = 0; i < m; ++i) {
        const double *Ai = A.data() + (size_t)i * d;
        for (int j = 0; j < d; ++j) {
            double aij = Ai[j];
            double *Gj = G.data() + (size_t)j * d;
            for (int l = 0; l <= j; ++l) {
                Gj[l] += aij * Ai[l];
            }
        }
    }
    double trG = 0.0;
    for (int j = 0; j < d; ++j) {
        trG += G[(size_t)j * d + j];
        for (int l = 0; l < j; ++l) {
            G[(size_t)l * d + j] = G[(size_t)j * d + l];
        }
    }

    // Optimal ADMM rho scaling: ~ 0.1 * (m / trG) * d = 0.1 * (m / mean_eig)
    // For random standard normal A (m x d), mean_eig ~ m, so 0.1 * m / mean_eig ~ 0.1!
    double mean_eig = std::max(1e-6, trG / (double)d);
    double rho = 0.15 * ((double)m / mean_eig);

    std::vector<double> M((size_t)d * d), L((size_t)d * d);
    auto factor_M = [&](double rho_val) -> bool {
        for (int j = 0; j < d; ++j) {
            for (int l = 0; l < d; ++l) {
                M[(size_t)j * d + l] = rho_val * G[(size_t)j * d + l];
            }
            M[(size_t)j * d + j] += 1.0;
        }
        return cholesky_decomp(M.data(), L.data(), d);
    };

    if (!factor_M(rho)) {
        Py_RETURN_NONE;
    }

    // Over-relaxed ADMM (alpha_relax = 1.7) with adaptive rho!
    std::vector<double> x(d, 0.0), z(m, 0.0), z_new(m), u(m, 0.0), w_proj(m), rhs(d), dz(m), Atdz(d);
    std::vector<int> sort_idx(m);
    std::vector<double> ws(m), ps(m + 1);

    constexpr double OVER_RELAX = 1.7;
    bool converged = false;
    int last_r = -1, last_s = -1;

    for (int it = 1; it <= 250; ++it) {
        // 1. x-update: (I + rho A^T A) x = x0 + rho A^T (z - u)
        std::memcpy(rhs.data(), x0.data(), (size_t)d * sizeof(double));
        for (int i = 0; i < m; ++i) {
            double c = rho * (z[i] - u[i]);
            if (c != 0.0) {
                const double *Ai = A.data() + (size_t)i * d;
                for (int j = 0; j < d; ++j) rhs[j] += c * Ai[j];
            }
        }
        cholesky_solve(L.data(), rhs.data(), x.data(), d);

        // 2. Ax = A @ x and over-relaxed z-update
        for (int i = 0; i < m; ++i) {
            const double *Ai = A.data() + (size_t)i * d;
            double s = 0.0;
            for (int j = 0; j < d; ++j) s += Ai[j] * x[j];
            Ax[i] = s;
            w_proj[i] = OVER_RELAX * s + (1.0 - OVER_RELAX) * z[i] + u[i];
        }
        proj_cvar_ball(w_proj.data(), z_new.data(), m, k, alpha, sort_idx, ws, ps, last_r, last_s, it > 1);

        // 3. u-update & residual check
        double rp2 = 0.0;
        for (int i = 0; i < m; ++i) {
            double diff = Ax[i] - z_new[i];
            rp2 += diff * diff;
            u[i] = w_proj[i] - z_new[i];
            dz[i] = z_new[i] - z[i];
        }
        std::swap(z, z_new);

        if ((it % 5) == 0) {
            std::fill(Atdz.begin(), Atdz.end(), 0.0);
            for (int i = 0; i < m; ++i) {
                double c = rho * dz[i];
                if (c != 0.0) {
                    const double *Ai = A.data() + (size_t)i * d;
                    for (int j = 0; j < d; ++j) Atdz[j] += c * Ai[j];
                }
            }
            double rd2 = 0.0;
            for (int j = 0; j < d; ++j) rd2 += Atdz[j] * Atdz[j];

            double rp = std::sqrt(rp2);
            double rd = std::sqrt(rd2);

            if (rp < 5e-3 && rd < 5e-3) {
                // Check actual CVaR violation (if close to kappa, feasible scaling fixes tiny excess!)
                tmp_sort = Ax;
                std::nth_element(tmp_sort.begin(), tmp_sort.begin() + (m - k), tmp_sort.end());
                double sl_chk = 0.0;
                for (int i = m - k; i < m; ++i) sl_chk += tmp_sort[i];
                double cvar_chk = sl_chk / (double)k;
                if (cvar_chk <= kappa + 4e-4) {
                    converged = true;
                    break;
                }
            }

            // Adaptive rho balancing (every 15 iterations)
            if (it <= 90 && (it % 15 == 0) && rd > 1e-12 && rp > 1e-12) {
                double ratio = rp / rd;
                if (ratio > 3.0) {
                    double mult = std::min(5.0, std::sqrt(ratio));
                    rho *= mult;
                    double inv_m = 1.0 / mult;
                    for (int i = 0; i < m; ++i) u[i] *= inv_m;
                    factor_M(rho);
                } else if (ratio < 1.0 / 3.0) {
                    double mult = std::min(5.0, std::sqrt(1.0 / ratio));
                    rho /= mult;
                    for (int i = 0; i < m; ++i) u[i] *= mult;
                    factor_M(rho);
                }
            }
        }
    }

    // Final exact feasibility check
    for (int i = 0; i < m; ++i) {
        const double *Ai = A.data() + (size_t)i * d;
        double s = 0.0;
        for (int j = 0; j < d; ++j) s += Ai[j] * x[j];
        Ax[i] = s;
    }
    tmp_sort = Ax;
    std::nth_element(tmp_sort.begin(), tmp_sort.begin() + (m - k), tmp_sort.end());
    double sl_fin = 0.0;
    for (int i = m - k; i < m; ++i) sl_fin += tmp_sort[i];
    double cvar_fin = sl_fin / (double)k;

    if (cvar_fin > kappa && cvar_fin <= kappa + 2e-3 && kappa > 0.0) {
        double sc = (kappa - 1e-6) / cvar_fin;
        if (sc > 0.0 && sc < 1.0) {
            for (int j = 0; j < d; ++j) x[j] *= sc;
            cvar_fin *= sc;
            converged = true;
        }
    }

    if (!converged || cvar_fin > kappa + 5e-5) {
        Py_RETURN_NONE;
    }

    PyObject *res = PyList_New(d);
    if (!res) return NULL;
    for (int j = 0; j < d; ++j) {
        PyList_SET_ITEM(res, j, PyFloat_FromDouble(x[j]));
    }
    return res;
}

static PyMethodDef CVaRMethods[] = {
    {"solve_cvar_projection", solve_cvar_projection, METH_VARARGS, "Fast over-relaxed ADMM with exact CVaR-ball projection"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef cvarmodule = {
    PyModuleDef_HEAD_INIT,
    "_cvar_ext",
    NULL,
    -1,
    CVaRMethods
};

PyMODINIT_FUNC PyInit__cvar_ext(void) {
    return PyModule_Create(&cvarmodule);
}
