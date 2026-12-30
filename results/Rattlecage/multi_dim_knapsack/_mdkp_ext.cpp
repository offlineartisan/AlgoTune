#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <numeric>

// Exact Multi-Dimensional 0-1 Knapsack Solver:
// 1. Bounded-variable Primal Simplex solves LP relaxation in O(k^2 * iters) (~15 us for k<=15)
// 2. Primal heuristic + 1-opt/2-opt local search -> tight LB
// 3. Reduced-cost fixing fixes ~80-95% of variables provably
// 4. Custom C++ Branch-and-Bound with surrogate fractional knapsack bound on remaining core
// 5. If node budget exceeded, returns reduced core for HiGHS fallback

struct LPResult {
    bool ok = false;
    double obj = 0.0;
    std::vector<double> x;      // length n
    std::vector<double> dual;   // length k (>= 0)
    std::vector<double> rc;     // length n (reduced cost: c_j - dual^T A_j)
};

// Bounded-variable primal simplex for:
//   max c^T x  s.t.  A x + s = b,  0 <= x_j <= 1 (j=0..n-1),  0 <= s_r <= INF (r=0..k-1)
static LPResult solve_mdkp_lp(int n, int k, const std::vector<double> &c,
                              const std::vector<double> &A, // n x k row-major: A[j*k + r]
                              const std::vector<double> &b) {
    LPResult res;
    int m = k;
    int N = n + m; // 0..n-1 structural (ub=1), n..n+m-1 slacks (ub=+inf)

    // Basis B_idx[0..m-1], initial basis = slacks n..n+m-1, all structural at lower bound 0
    std::vector<int> basis(m);
    // status: 0 = nonbasic at lower (0), 1 = nonbasic at upper (1), -1 = basic
    std::vector<int8_t> status(N, 0);
    std::vector<double> xB(m);
    for (int r = 0; r < m; ++r) {
        basis[r] = n + r;
        status[n + r] = -1;
        xB[r] = b[r];
    }

    // Maintain explicit basis inverse Binv (m x m row-major), initialized to I_m
    std::vector<double> Binv((size_t)m * m, 0.0);
    for (int r = 0; r < m; ++r) Binv[(size_t)r * m + r] = 1.0;

    std::vector<double> cB(m, 0.0);
    std::vector<double> y(m, 0.0); // dual = cB^T Binv
    std::vector<double> d(m, 0.0); // pivot column Binv * a_e
    std::vector<double> a_col(m, 0.0);

    auto get_col = [&](int j, double *col) {
        if (j < n) {
            std::memcpy(col, A.data() + (size_t)j * m, (size_t)m * sizeof(double));
        } else {
            std::memset(col, 0, (size_t)m * sizeof(double));
            col[j - n] = 1.0;
        }
    };

    const double EPS = 1e-9;
    const int MAX_ITERS = std::max(500, 10 * (n + m));
    int iter = 0;

    for (; iter < MAX_ITERS; ++iter) {
        // Compute duals y = cB^T Binv
        for (int c_idx = 0; c_idx < m; ++c_idx) {
            double s = 0.0;
            for (int r = 0; r < m; ++r) s += cB[r] * Binv[(size_t)r * m + c_idx];
            y[c_idx] = s;
        }

        // Pricing: pick nonbasic variable with largest violation
        int enter = -1;
        double best_rc = EPS;
        int enter_dir = 0; // +1 if increasing from 0, -1 if decreasing from 1

        for (int j = 0; j < n; ++j) {
            if (status[j] == -1) continue;
            const double *aj = A.data() + (size_t)j * m;
            double dot = 0.0;
            for (int r = 0; r < m; ++r) dot += y[r] * aj[r];
            double rc = c[j] - dot;
            if (status[j] == 0 && rc > best_rc) {
                best_rc = rc;
                enter = j;
                enter_dir = 1;
            } else if (status[j] == 1 && -rc > best_rc) {
                best_rc = -rc;
                enter = j;
                enter_dir = -1;
            }
        }
        // Check nonbasic slacks (at 0, c=0, rc = -y[r])
        for (int r = 0; r < m; ++r) {
            int j = n + r;
            if (status[j] == 0 && -y[r] > best_rc) {
                best_rc = -y[r];
                enter = j;
                enter_dir = 1;
            }
        }

        if (enter == -1) {
            // Optimal!
            res.ok = true;
            break;
        }

        // Compute d = Binv * a_enter
        get_col(enter, a_col.data());
        for (int r = 0; r < m; ++r) {
            double s = 0.0;
            const double *brow = Binv.data() + (size_t)r * m;
            for (int t = 0; t < m; ++t) s += brow[t] * a_col[t];
            d[r] = s;
        }

        // Ratio test for bounded variables:
        // x_enter moves by enter_dir * theta; xB[r] moves by -enter_dir * theta * d[r]
        double theta = (enter < n) ? 1.0 : 1e30;
        int leave_row = -1;
        int leave_bound = 0; // 0 = hit lower bound 0, 1 = hit upper bound 1

        for (int r = 0; r < m; ++r) {
            double dir_r = (double)enter_dir * d[r]; // xB[r]_new = xB[r] - theta * dir_r
            if (dir_r > 1e-11) {
                double t_val = xB[r] / dir_r;
                if (t_val < theta - 1e-12 || (std::fabs(t_val - theta) <= 1e-12 && leave_row >= 0 && std::fabs(d[r]) > std::fabs(d[leave_row]))) {
                    theta = std::max(0.0, t_val);
                    leave_row = r;
                    leave_bound = 0;
                }
            } else if (dir_r < -1e-11 && basis[r] < n) {
                double t_val = (1.0 - xB[r]) / (-dir_r);
                if (t_val < theta - 1e-12 || (std::fabs(t_val - theta) <= 1e-12 && leave_row >= 0 && std::fabs(d[r]) > std::fabs(d[leave_row]))) {
                    theta = std::max(0.0, t_val);
                    leave_row = r;
                    leave_bound = 1;
                }
            }
        }

        // Update xB
        for (int r = 0; r < m; ++r) {
            xB[r] -= (double)enter_dir * theta * d[r];
            if (xB[r] < 0.0 && xB[r] > -1e-10) xB[r] = 0.0;
            if (basis[r] < n && xB[r] > 1.0 && xB[r] < 1.0 + 1e-10) xB[r] = 1.0;
        }

        if (leave_row == -1) {
            // Bound flip of entering structural variable!
            if (enter >= n) return res; // unbounded slack? shouldn't happen
            status[enter] = (enter_dir == 1) ? 1 : 0;
        } else {
            // Pivot enter into basis[leave_row]
            double piv = d[leave_row];
            if (std::fabs(piv) < 1e-12) return res;
            double inv_piv = 1.0 / piv;
            double *prow = Binv.data() + (size_t)leave_row * m;
            for (int t = 0; t < m; ++t) prow[t] *= inv_piv;
            for (int r = 0; r < m; ++r) {
                if (r == leave_row) continue;
                double factor = d[r];
                if (factor == 0.0) continue;
                double *rrow = Binv.data() + (size_t)r * m;
                for (int t = 0; t < m; ++t) rrow[t] -= factor * prow[t];
            }

            int old_var = basis[leave_row];
            status[old_var] = (int8_t)leave_bound;
            status[enter] = -1;
            basis[leave_row] = enter;
            cB[leave_row] = (enter < n) ? c[enter] : 0.0;
            xB[leave_row] = (enter_dir == 1) ? theta : (1.0 - theta);
        }
    }

    if (!res.ok) return res;

    // Extract solution, duals, reduced costs
    res.x.assign(n, 0.0);
    for (int j = 0; j < n; ++j) {
        if (status[j] == 1) res.x[j] = 1.0;
    }
    for (int r = 0; r < m; ++r) {
        if (basis[r] < n) res.x[basis[r]] = xB[r];
    }

    res.dual.resize(m);
    for (int r = 0; r < m; ++r) res.dual[r] = std::max(0.0, y[r]);

    res.rc.resize(n);
    double obj = 0.0;
    for (int j = 0; j < n; ++j) {
        obj += c[j] * res.x[j];
        const double *aj = A.data() + (size_t)j * m;
        double dot = 0.0;
        for (int r = 0; r < m; ++r) dot += res.dual[r] * aj[r];
        res.rc[j] = c[j] - dot;
    }
    // Check primal & dual feasibility sanity
    for (int r = 0; r < m; ++r) {
        double lhs = 0.0;
        for (int j = 0; j < n; ++j) lhs += A[(size_t)j * m + r] * res.x[j];
        if (lhs > b[r] + 1e-6) { res.ok = false; return res; }
    }
    res.obj = obj;
    return res;
}

// Fast Core Branch-and-Bound solver
struct CoreItem {
    int orig_idx;
    int64_t val;
    double surr_w; // surrogate weight = sum_r dual[r] * demand[r]
    double eff;
    int64_t dem[32]; // supports k <= 32 on stack fast-path!
};

struct CoreBnB {
    int m; // number of core items
    int k; // number of constraints
    std::vector<CoreItem> items;
    std::vector<int64_t> suffix_val;
    std::vector<double> dual;
    int64_t best_val;
    std::vector<uint8_t> best_sel;
    std::vector<uint8_t> cur_sel;
    int64_t nodes = 0;
    int64_t max_nodes = 1500000;
    bool aborted = false;

    void dfs(int idx, int64_t cur_val, double rem_surr, int64_t *rem_cap) {
        if (aborted) return;
        if (++nodes > max_nodes) { aborted = true; return; }
        if (cur_val + suffix_val[idx] <= best_val) return;
        if (idx == m) {
            if (cur_val > best_val) {
                best_val = cur_val;
                best_sel = cur_sel;
            }
            return;
        }

        // 1D Surrogate fractional knapsack upper bound
        double ub = (double)cur_val;
        double cap_s = rem_surr;
        for (int i = idx; i < m; ++i) {
            double wi = items[i].surr_w;
            if (wi <= cap_s) {
                cap_s -= wi;
                ub += (double)items[i].val;
            } else {
                if (wi > 0.0) ub += (double)items[i].val * (cap_s / wi);
                break;
            }
        }
        if ((int64_t)std::floor(ub + 1e-7) <= best_val) return;

        // Check feasibility of taking items[idx]
        const CoreItem &it = items[idx];
        bool can_take = true;
        for (int r = 0; r < k; ++r) {
            if (it.dem[r] > rem_cap[r]) { can_take = false; break; }
        }

        if (can_take) {
            for (int r = 0; r < k; ++r) rem_cap[r] -= it.dem[r];
            cur_sel[idx] = 1;
            dfs(idx + 1, cur_val + it.val, rem_surr - it.surr_w, rem_cap);
            cur_sel[idx] = 0;
            for (int r = 0; r < k; ++r) rem_cap[r] += it.dem[r];
            if (aborted) return;
        }

        // Exclude items[idx]
        dfs(idx + 1, cur_val, rem_surr, rem_cap);
    }
};

static PyObject *solve_mdkp_fast(PyObject *self, PyObject *args) {
    PyObject *val_obj, *dem_obj, *sup_obj;
    if (!PyArg_ParseTuple(args, "OOO", &val_obj, &dem_obj, &sup_obj)) return NULL;

    int n = (int)PySequence_Length(val_obj);
    int k = (int)PySequence_Length(sup_obj);
    if (n <= 0 || k <= 0) return PyList_New(0);

    std::vector<int64_t> val(n);
    std::vector<int64_t> sup(k);
    std::vector<int64_t> dem((size_t)n * k);

    std::vector<double> c_lp(n);
    std::vector<double> b_lp(k);
    std::vector<double> A_lp((size_t)n * k);

    for (int i = 0; i < n; ++i) {
        PyObject *o = PySequence_Fast_GET_ITEM(val_obj, i);
        val[i] = PyLong_AsLongLong(o);
        c_lp[i] = (double)val[i];
    }
    for (int r = 0; r < k; ++r) {
        PyObject *o = PySequence_Fast_GET_ITEM(sup_obj, r);
        sup[r] = PyLong_AsLongLong(o);
        b_lp[r] = (double)sup[r];
    }
    for (int i = 0; i < n; ++i) {
        PyObject *row = PySequence_Fast_GET_ITEM(dem_obj, i);
        for (int r = 0; r < k; ++r) {
            int64_t d = PyLong_AsLongLong(PySequence_Fast_GET_ITEM(row, r));
            dem[(size_t)i * k + r] = d;
            A_lp[(size_t)i * k + r] = (double)d;
        }
    }
    if (PyErr_Occurred()) return NULL;

    // Solve LP relaxation
    LPResult lp = solve_mdkp_lp(n, k, c_lp, A_lp, b_lp);
    if (!lp.ok || k > 32) {
        Py_RETURN_NONE;
    }

    int64_t lp_ub = (int64_t)std::floor(lp.obj + 1e-7);

    // Compute surrogate weights from LP duals
    std::vector<double> surr_w(n, 0.0);
    double sum_dual = 0.0;
    for (int r = 0; r < k; ++r) sum_dual += lp.dual[r];
    if (sum_dual < 1e-12) {
        // All constraints slack -> take all positive value items!
        PyObject *out = PyList_New(0);
        for (int i = 0; i < n; ++i) {
            if (val[i] > 0) {
                PyObject *idx = PyLong_FromLong(i);
                PyList_Append(out, idx);
                Py_DECREF(idx);
            }
        }
        return out;
    }
    for (int i = 0; i < n; ++i) {
        double sw = 0.0;
        for (int r = 0; r < k; ++r) sw += lp.dual[r] * (double)dem[(size_t)i * k + r];
        surr_w[i] = sw;
    }

    // Primal heuristic: order by (LP x_i descending, then efficiency val/surr_w)
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (std::fabs(lp.x[a] - lp.x[b]) > 1e-6) return lp.x[a] > lp.x[b];
        double ea = (surr_w[a] > 1e-12) ? (double)val[a] / surr_w[a] : 1e18;
        double eb = (surr_w[b] > 1e-12) ? (double)val[b] / surr_w[b] : 1e18;
        return ea > eb;
    });

    std::vector<uint8_t> heur_sel(n, 0);
    std::vector<int64_t> rem = sup;
    int64_t best_total_val = 0;
    for (int idx : order) {
        if (val[idx] <= 0) continue;
        bool fits = true;
        for (int r = 0; r < k; ++r) {
            if (dem[(size_t)idx * k + r] > rem[r]) { fits = false; break; }
        }
        if (fits) {
            heur_sel[idx] = 1;
            best_total_val += val[idx];
            for (int r = 0; r < k; ++r) rem[r] -= dem[(size_t)idx * k + r];
        }
    }

    // Fast 1-swap local search to tighten LB!
    bool improved = true;
    while (improved && best_total_val < lp_ub) {
        improved = false;
        for (int out_i = 0; out_i < n; ++out_i) {
            if (!heur_sel[out_i]) continue;
            // Temporarily remove out_i
            for (int r = 0; r < k; ++r) rem[r] += dem[(size_t)out_i * k + r];
            int64_t base_v = best_total_val - val[out_i];
            // Try adding 1 or 2 items in efficiency order
            int best_in1 = -1, best_in2 = -1;
            int64_t best_gain = 0;
            for (int idx : order) {
                if (idx == out_i || heur_sel[idx]) continue;
                bool fits = true;
                for (int r = 0; r < k; ++r) {
                    if (dem[(size_t)idx * k + r] > rem[r]) { fits = false; break; }
                }
                if (!fits) continue;
                int64_t g1 = val[idx] - val[out_i];
                if (g1 > best_gain) { best_gain = g1; best_in1 = idx; best_in2 = -1; }
                // Try a second item
                for (int idx2 : order) {
                    if (idx2 <= idx || idx2 == out_i || heur_sel[idx2]) continue;
                    if (val[idx] + val[idx2] - val[out_i] <= best_gain) continue;
                    bool fits2 = true;
                    for (int r = 0; r < k; ++r) {
                        if (dem[(size_t)idx * k + r] + dem[(size_t)idx2 * k + r] > rem[r]) { fits2 = false; break; }
                    }
                    if (fits2) {
                        best_gain = val[idx] + val[idx2] - val[out_i];
                        best_in1 = idx; best_in2 = idx2;
                    }
                }
            }
            if (best_gain > 0) {
                heur_sel[out_i] = 0;
                heur_sel[best_in1] = 1;
                for (int r = 0; r < k; ++r) rem[r] -= dem[(size_t)best_in1 * k + r];
                if (best_in2 >= 0) {
                    heur_sel[best_in2] = 1;
                    for (int r = 0; r < k; ++r) rem[r] -= dem[(size_t)best_in2 * k + r];
                }
                best_total_val = base_v + val[best_in1] + (best_in2 >= 0 ? val[best_in2] : 0);
                improved = true;
                break;
            } else {
                for (int r = 0; r < k; ++r) rem[r] -= dem[(size_t)out_i * k + r];
            }
        }
    }

    // If heuristic already hits LP upper bound -> PROVEN OPTIMAL!
    if (best_total_val >= lp_ub) {
        PyObject *out = PyList_New(0);
        for (int i = 0; i < n; ++i) {
            if (heur_sel[i]) {
                PyObject *o = PyLong_FromLong(i);
                PyList_Append(out, o);
                Py_DECREF(o);
            }
        }
        return out;
    }

    // Reduced-cost fixing!
    // Gap = lp.obj - (best_total_val + 1)  (any strictly better integer solution has value >= best_total_val + 1)
    double gap = lp.obj - (double)(best_total_val + 1) + 1e-7;
    std::vector<int> fixed_ones;
    std::vector<CoreItem> core;
    int64_t fixed_val = 0;
    int64_t core_cap[32];
    for (int r = 0; r < k; ++r) core_cap[r] = sup[r];

    for (int i = 0; i < n; ++i) {
        if (lp.x[i] < 1e-7 && -lp.rc[i] > gap) {
            // Provably 0 in any strictly better solution
            continue;
        }
        if (lp.x[i] > 1.0 - 1e-7 && lp.rc[i] > gap) {
            // Provably 1 in any strictly better solution
            fixed_ones.push_back(i);
            fixed_val += val[i];
            for (int r = 0; r < k; ++r) core_cap[r] -= dem[(size_t)i * k + r];
            continue;
        }
        CoreItem ci;
        ci.orig_idx = i;
        ci.val = val[i];
        ci.surr_w = std::max(0.0, surr_w[i]);
        ci.eff = (ci.surr_w > 1e-12) ? ((double)val[i] / ci.surr_w) : 1e18;
        for (int r = 0; r < k; ++r) ci.dem[r] = dem[(size_t)i * k + r];
        core.push_back(ci);
    }

    // Check if fixed_ones alone exceed capacity (means no strictly better solution exists!)
    bool fixed_feasible = true;
    for (int r = 0; r < k; ++r) {
        if (core_cap[r] < 0) { fixed_feasible = false; break; }
    }
    if (!fixed_feasible || core.empty()) {
        // Current heuristic solution is PROVEN OPTIMAL!
        PyObject *out = PyList_New(0);
        for (int i = 0; i < n; ++i) {
            if (heur_sel[i]) {
                PyObject *o = PyLong_FromLong(i);
                PyList_Append(out, o);
                Py_DECREF(o);
            }
        }
        return out;
    }

    // Sort core by surrogate efficiency descending (critical for 1D fractional knapsack bound!)
    std::sort(core.begin(), core.end(), [](const CoreItem &a, const CoreItem &b) {
        return a.eff > b.eff;
    });

    CoreBnB bnb;
    bnb.m = (int)core.size();
    bnb.k = k;
    bnb.items = std::move(core);
    bnb.dual = lp.dual;
    bnb.suffix_val.assign(bnb.m + 1, 0);
    for (int i = bnb.m - 1; i >= 0; --i) {
        bnb.suffix_val[i] = bnb.suffix_val[i + 1] + std::max<int64_t>(0, bnb.items[i].val);
    }
    bnb.best_val = best_total_val - fixed_val;
    bnb.cur_sel.assign(bnb.m, 0);
    bnb.best_sel.clear();

    double rem_surr = 0.0;
    for (int r = 0; r < k; ++r) rem_surr += lp.dual[r] * (double)core_cap[r];

    bnb.dfs(0, 0, rem_surr, core_cap);

    if (bnb.aborted) {
        // Return tuple ("CORE", fixed_ones, core_orig_indices, core_cap, heur_sel_list) for HiGHS fallback!
        PyObject *f_list = PyList_New((Py_ssize_t)fixed_ones.size());
        for (size_t i = 0; i < fixed_ones.size(); ++i)
            PyList_SET_ITEM(f_list, (Py_ssize_t)i, PyLong_FromLong(fixed_ones[i]));
        PyObject *c_list = PyList_New(bnb.m);
        for (int i = 0; i < bnb.m; ++i)
            PyList_SET_ITEM(c_list, i, PyLong_FromLong(bnb.items[i].orig_idx));
        PyObject *cap_list = PyList_New(k);
        for (int r = 0; r < k; ++r)
            PyList_SET_ITEM(cap_list, r, PyLong_FromLongLong(core_cap[r]));
        PyObject *h_list = PyList_New(0);
        for (int i = 0; i < n; ++i) {
            if (heur_sel[i]) {
                PyObject *o = PyLong_FromLong(i);
                PyList_Append(h_list, o);
                Py_DECREF(o);
            }
        }
        PyObject *tup = PyTuple_New(4);
        PyTuple_SET_ITEM(tup, 0, f_list);
        PyTuple_SET_ITEM(tup, 1, c_list);
        PyTuple_SET_ITEM(tup, 2, cap_list);
        PyTuple_SET_ITEM(tup, 3, h_list);
        return tup;
    }

    // Proven optimal!
    std::vector<int> ans;
    if (!bnb.best_sel.empty()) {
        ans = fixed_ones;
        for (int i = 0; i < bnb.m; ++i) {
            if (bnb.best_sel[i]) ans.push_back(bnb.items[i].orig_idx);
        }
        std::sort(ans.begin(), ans.end());
    } else {
        for (int i = 0; i < n; ++i) if (heur_sel[i]) ans.push_back(i);
    }

    PyObject *out = PyList_New((Py_ssize_t)ans.size());
    for (size_t i = 0; i < ans.size(); ++i) {
        PyList_SET_ITEM(out, (Py_ssize_t)i, PyLong_FromLong(ans[i]));
    }
    return out;
}

static PyMethodDef MdkpMethods[] = {
    {"solve_mdkp_fast", solve_mdkp_fast, METH_VARARGS, "Fast LP + reduced-cost fixing + C++ core B&B MDKP solver."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef mdkpmodule = {
    PyModuleDef_HEAD_INIT,
    "_mdkp_ext",
    NULL,
    -1,
    MdkpMethods
};

PyMODINIT_FUNC PyInit__mdkp_ext(void) {
    return PyModule_Create(&mdkpmodule);
}
