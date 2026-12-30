#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <cstdint>
#include <vector>

struct MDSSolver64 {
    int n;
    uint64_t adj[64]; // Closed neighborhood N[v]
    int best_k;
    uint64_t best_mask;

    static inline int popcnt(uint64_t x) {
        return __builtin_popcountll(x);
    }

    // Fast greedy upper bound
    void greedy_ub(uint64_t undom, uint64_t cands, uint64_t chosen, int cur_k) {
        while (undom) {
            int best_v = -1, best_c = -1;
            uint64_t m = cands;
            while (m) {
                int v = __builtin_ctzll(m);
                m &= m - 1;
                int c = popcnt(adj[v] & undom);
                if (c > best_c) { best_c = c; best_v = v; }
            }
            if (best_v < 0 || best_c <= 0) return;
            chosen |= (1ULL << best_v);
            undom &= ~adj[best_v];
            cands &= ~(1ULL << best_v);
            cur_k++;
        }
        if (cur_k < best_k) {
            best_k = cur_k;
            best_mask = chosen;
        }
    }

    // Compute lower bound: max of sorted-coverage LB and greedy disjoint-coverer packing LB
    int lower_bound(uint64_t undom, uint64_t cands) const {
        int u_cnt = popcnt(undom);
        if (u_cnt == 0) return 0;

        // 1) Bucket-sorted coverage lower bound
        int max_c = 0;
        int deg_hist[65] = {0};
        uint64_t m = cands;
        while (m) {
            int v = __builtin_ctzll(m);
            m &= m - 1;
            int c = popcnt(adj[v] & undom);
            if (c > 0) {
                deg_hist[c]++;
                if (c > max_c) max_c = c;
            }
        }
        if (max_c == 0) return 1000;
        int lb1 = 0;
        int rem = u_cnt;
        for (int c = max_c; c >= 1 && rem > 0; --c) {
            int cnt = deg_hist[c];
            if (cnt == 0) continue;
            int take = (rem + c - 1) / c;
            if (take <= cnt) {
                lb1 += take;
                rem = 0;
                break;
            } else {
                lb1 += cnt;
                rem -= cnt * c;
            }
        }
        if (rem > 0) return 1000;

        // 2) Packing lower bound (disjoint coverer sets among undominated vertices, min-degree first)
        // Collect (coverer_count, v)
        int pack_lb = 0;
        uint64_t used_cands = 0;
        // Quick 2-pass greedy packing: pick vertices with fewest coverers first
        int u_list[64];
        int u_deg[64];
        int u_len = 0;
        uint64_t um = undom;
        while (um) {
            int w = __builtin_ctzll(um);
            um &= um - 1;
            int d = popcnt(adj[w] & cands);
            if (d == 0) return 1000;
            u_list[u_len] = w;
            u_deg[u_len] = d;
            u_len++;
        }
        // Simple greedy selection by increasing degree (buckets 1..16 or scan)
        // Selection sort only for disjoint picks
        for (int i = 0; i < u_len; ++i) {
            // Find min-deg remaining element
            int best_idx = i;
            for (int j = i + 1; j < u_len; ++j) {
                if (u_deg[j] < u_deg[best_idx]) best_idx = j;
            }
            std::swap(u_list[i], u_list[best_idx]);
            std::swap(u_deg[i], u_deg[best_idx]);
            uint64_t cov = adj[u_list[i]] & cands;
            if ((cov & used_cands) == 0) {
                pack_lb++;
                used_cands |= cov;
            }
        }
        return std::max(lb1, pack_lb);
    }

    void dfs(uint64_t undom, uint64_t cands, uint64_t chosen, int cur_k) {
        // Unit propagation + dominance pruning loop
        while (undom) {
            if (cur_k >= best_k) return;

            // Remove useless candidates (cover nothing in undom)
            uint64_t useful = 0;
            uint64_t m = cands;
            while (m) {
                int v = __builtin_ctzll(m);
                m &= m - 1;
                if (adj[v] & undom) useful |= (1ULL << v);
            }
            cands = useful;

            // Find undominated vertex with minimum number of coverers (MRV)
            int best_w = -1, min_cov = 1000;
            uint64_t um = undom;
            while (um) {
                int w = __builtin_ctzll(um);
                um &= um - 1;
                int d = popcnt(adj[w] & cands);
                if (d == 0) return; // Uncoverable -> infeasible!
                if (d < min_cov) {
                    min_cov = d;
                    best_w = w;
                    if (d == 1) break;
                }
            }
            if (min_cov == 1) {
                // Forced vertex!
                int v = __builtin_ctzll(adj[best_w] & cands);
                chosen |= (1ULL << v);
                undom &= ~adj[v];
                cands &= ~(1ULL << v);
                cur_k++;
                continue;
            }

            // Check dominance among candidates when branching needed
            // Candidate u is dominated by v if (adj[u] & undom) is subset of (adj[v] & undom)
            // Keep fast: only remove dominated candidates that are in the coverers of best_w or all cands
            bool reduced = false;
            int clist[64];
            uint64_t ccov[64];
            int clen = 0;
            m = cands;
            while (m) {
                int v = __builtin_ctzll(m);
                m &= m - 1;
                clist[clen] = v;
                ccov[clen] = adj[v] & undom;
                clen++;
            }
            for (int i = 0; i < clen; ++i) {
                if (!(cands & (1ULL << clist[i]))) continue;
                uint64_t ci = ccov[i];
                for (int j = 0; j < clen; ++j) {
                    if (i == j || !(cands & (1ULL << clist[j]))) continue;
                    uint64_t cj = ccov[j];
                    if ((ci & cj) == ci) {
                        // ci is subset of cj; if equal, break tie by index (remove larger idx)
                        if (ci != cj || i > j) {
                            cands &= ~(1ULL << clist[i]);
                            reduced = true;
                            break;
                        }
                    }
                }
            }
            if (reduced) continue; // Re-run unit propagation!

            // Lower bound check
            int lb = lower_bound(undom, cands);
            if (cur_k + lb >= best_k) return;

            // Re-find MRV vertex best_w and branch on its coverers ordered by descending coverage
            uint64_t cov_mask = adj[best_w] & cands;
            int branch_v[64];
            int branch_c[64];
            int b_len = 0;
            while (cov_mask) {
                int v = __builtin_ctzll(cov_mask);
                cov_mask &= cov_mask - 1;
                branch_v[b_len] = v;
                branch_c[b_len] = popcnt(adj[v] & undom);
                b_len++;
            }
            // Sort descending by coverage
            for (int i = 0; i < b_len; ++i) {
                int best_i = i;
                for (int j = i + 1; j < b_len; ++j) {
                    if (branch_c[j] > branch_c[best_i]) best_i = j;
                }
                std::swap(branch_v[i], branch_v[best_i]);
                std::swap(branch_c[i], branch_c[best_i]);
            }

            uint64_t rem_cands = cands;
            for (int i = 0; i < b_len; ++i) {
                int v = branch_v[i];
                rem_cands &= ~(1ULL << v);
                dfs(undom & ~adj[v], rem_cands, chosen | (1ULL << v), cur_k + 1);
                if (cur_k + lb >= best_k) return;
            }
            return;
        }

        if (cur_k < best_k) {
            best_k = cur_k;
            best_mask = chosen;
        }
    }

    std::vector<int> solve() {
        uint64_t all = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);
        best_k = n + 1;
        best_mask = all;

        // Multiple greedy heuristics for tight initial UB
        greedy_ub(all, all, 0ULL, 0);
        // Also try starting from each vertex of top degree
        int degs[64];
        for (int i = 0; i < n; ++i) degs[i] = popcnt(adj[i]);
        for (int start = 0; start < n; ++start) {
            greedy_ub(all & ~adj[start], all & ~(1ULL << start), 1ULL << start, 1);
        }

        dfs(all, all, 0ULL, 0);

        std::vector<int> res;
        uint64_t m = best_mask;
        while (m) {
            int v = __builtin_ctzll(m);
            m &= m - 1;
            res.push_back(v);
        }
        return res;
    }
};

static PyObject *py_solve_mds(PyObject *self, PyObject *arg) {
    Py_ssize_t n = PySequence_Size(arg);
    if (n < 0) return NULL;
    if (n == 0) return PyList_New(0);
    if (n > 64) {
        Py_RETURN_NONE; // Signal fallback to CP-SAT for N > 64
    }

    MDSSolver64 solver;
    solver.n = (int)n;
    for (int i = 0; i < (int)n; ++i) {
        PyObject *row = PyList_CheckExact(arg) ? PyList_GET_ITEM(arg, i) : PySequence_GetItem(arg, i);
        uint64_t mask = (1ULL << i);
        if (PyList_CheckExact(row)) {
            PyObject **items = ((PyListObject *)row)->ob_item;
            for (int j = 0; j < (int)n; ++j) {
                if (PyLong_AsLong(items[j]) != 0) mask |= (1ULL << j);
            }
        } else {
            for (int j = 0; j < (int)n; ++j) {
                PyObject *v = PySequence_GetItem(row, j);
                if (PyLong_AsLong(v) != 0) mask |= (1ULL << j);
                Py_DECREF(v);
            }
        }
        if (!PyList_CheckExact(arg)) Py_DECREF(row);
        solver.adj[i] = mask;
    }

    std::vector<int> ans = solver.solve();
    PyObject *out = PyList_New((Py_ssize_t)ans.size());
    for (size_t i = 0; i < ans.size(); ++i) {
        PyList_SET_ITEM(out, (Py_ssize_t)i, PyLong_FromLong(ans[i]));
    }
    return out;
}

static PyMethodDef methods[] = {
    {"solve_mds", py_solve_mds, METH_O, "Fast bitset branch-and-bound minimum dominating set"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_mds_fast",
    NULL,
    -1,
    methods
};

PyMODINIT_FUNC PyInit__mds_fast(void) {
    return PyModule_Create(&moduledef);
}
