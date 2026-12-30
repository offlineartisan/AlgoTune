#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <vector>
#include <algorithm>
#include <cstring>

using u64 = uint64_t;
using i64 = int64_t;

// =========================================================================
// Fast exact MWIS solver for n <= 64 using uint64_t bitmasks
// Features:
//  - Connected component decomposition
//  - Exact reductions (isolated, simplicial/weight-dominated, neighborhood dominance)
//  - Greedy + 1-2 local search initial primal bound
//  - Branch-and-bound with Residual-Weight Clique Cover dual bound &
//    dual-conflict branching set (only branch on uncovered vertices!)
// =========================================================================

struct Solver64 {
    int n;
    u64 adj[64];
    i64 w[64];
    i64 best_w;
    u64 best_mask;

    void init_heuristic(u64 all_mask) {
        // 1. Greedy by weight / (deg + 1)
        auto run_greedy = [&](int mode) -> std::pair<i64, u64> {
            u64 rem = all_mask;
            u64 sol = 0;
            i64 sw = 0;
            while (rem) {
                int best_v = -1;
                double best_score = -1.0;
                u64 t = rem;
                while (t) {
                    int v = __builtin_ctzll(t);
                    t &= t - 1;
                    u64 nb = adj[v] & rem;
                    double score;
                    if (mode == 0) {
                        score = (double)w[v];
                    } else if (mode == 1) {
                        score = (double)w[v] / (double)(__builtin_popcountll(nb) + 1);
                    } else {
                        i64 nw = 0;
                        u64 nb2 = nb;
                        while (nb2) {
                            int u = __builtin_ctzll(nb2);
                            nb2 &= nb2 - 1;
                            nw += w[u];
                        }
                        score = (double)w[v] / (double)(nw + 1);
                    }
                    if (score > best_score) {
                        best_score = score;
                        best_v = v;
                    }
                }
                sol |= (1ULL << best_v);
                sw += w[best_v];
                rem &= ~(adj[best_v] | (1ULL << best_v));
            }
            // Fast 1-2 swap local search
            bool improved = true;
            while (improved) {
                improved = false;
                u64 s = sol;
                while (s) {
                    int v = __builtin_ctzll(s);
                    s &= s - 1;
                    u64 without_v = sol ^ (1ULL << v);
                    // Free vertices adjacent to v that have no other neighbor in sol
                    u64 free_cand = adj[v] & all_mask;
                    u64 fc = free_cand;
                    u64 valid_fc = 0;
                    while (fc) {
                        int u = __builtin_ctzll(fc);
                        fc &= fc - 1;
                        if ((adj[u] & without_v) == 0) {
                            valid_fc |= (1ULL << u);
                        }
                    }
                    if (!valid_fc) continue;
                    // Check single replacement or pair replacement
                    u64 a = valid_fc;
                    while (a) {
                        int u1 = __builtin_ctzll(a);
                        a &= a - 1;
                        if (w[u1] > w[v]) {
                            sol = without_v | (1ULL << u1);
                            sw += w[u1] - w[v];
                            improved = true;
                            goto next_iter;
                        }
                        u64 b = a & ~adj[u1];
                        while (b) {
                            int u2 = __builtin_ctzll(b);
                            b &= b - 1;
                            if (w[u1] + w[u2] > w[v]) {
                                sol = without_v | (1ULL << u1) | (1ULL << u2);
                                sw += w[u1] + w[u2] - w[v];
                                improved = true;
                                goto next_iter;
                            }
                        }
                    }
                }
                next_iter:;
            }
            return {sw, sol};
        };

        for (int mode = 0; mode < 3; ++mode) {
            auto [sw, sol] = run_greedy(mode);
            if (sw > best_w) {
                best_w = sw;
                best_mask = sol;
            }
        }
    }

    void dfs(u64 cand, i64 cur_w, u64 cur_mask) {
        // 1. Fast in-node reductions: isolated and dominated degree-1 vertices
        bool reduced = true;
        while (reduced && cand) {
            reduced = false;
            u64 t = cand;
            while (t) {
                int v = __builtin_ctzll(t);
                t &= t - 1;
                u64 nb = adj[v] & cand;
                if (nb == 0) {
                    cur_w += w[v];
                    cur_mask |= (1ULL << v);
                    cand ^= (1ULL << v);
                    reduced = true;
                } else if ((nb & (nb - 1)) == 0) {
                    int u = __builtin_ctzll(nb);
                    if (w[v] >= w[u]) {
                        cur_w += w[v];
                        cur_mask |= (1ULL << v);
                        cand &= ~((1ULL << v) | (1ULL << u));
                        t &= cand;
                        reduced = true;
                    }
                }
            }
        }

        if (!cand) {
            if (cur_w > best_w) {
                best_w = cur_w;
                best_mask = cur_mask;
            }
            return;
        }

        // Quick total weight check
        i64 budget = best_w - cur_w;
        i64 total_w = 0;
        {
            u64 t = cand;
            while (t) {
                int v = __builtin_ctzll(t);
                t &= t - 1;
                total_w += w[v];
            }
        }
        if (total_w <= budget) return;

        // 2. Residual-weight clique cover (dual LP bound) + dual-conflict branching set B
        // Vertices are sorted by decreasing weight (0 is heaviest).
        // We peel maximal cliques C with weight delta = min_{u in C} rw[u].
        // Any vertex whose rw reaches 0 BEFORE ub exceeds budget cannot alone help beat best_w,
        // so ANY improving solution must contain at least one vertex still in `rem` once ub > budget!
        i64 rw[64];
        {
            u64 t = cand;
            while (t) {
                int v = __builtin_ctzll(t);
                t &= t - 1;
                rw[v] = w[v];
            }
        }

        u64 rem = cand;
        i64 ub = 0;
        u64 branch_set = 0;

        while (rem) {
            // Pick vertex in rem: choose vertex with smallest degree in rem (or first/heaviest)
            // Picking heaviest first (ctzll) builds strong cliques around heavy nodes.
            int seed = __builtin_ctzll(rem);
            u64 clique = 1ULL << seed;
            u64 avail = rem & adj[seed];
            i64 min_rw = rw[seed];

            while (avail) {
                // Pick next vertex in avail (heaviest first)
                int u = __builtin_ctzll(avail);
                clique |= (1ULL << u);
                if (rw[u] < min_rw) min_rw = rw[u];
                avail &= adj[u];
            }

            if (ub + min_rw > budget) {
                // Everything still in `rem` forms a valid branching set!
                // Partial peel up to budget - ub would still leave all of `rem` active.
                branch_set = rem;
                break;
            }
            ub += min_rw;
            u64 c = clique;
            while (c) {
                int u = __builtin_ctzll(c);
                c &= c - 1;
                rw[u] -= min_rw;
                if (rw[u] == 0) {
                    rem ^= (1ULL << u);
                }
            }
        }

        if (branch_set == 0) {
            // Entire cand was covered with ub <= budget -> PRUNE!
            return;
        }

        // 3. Branch on vertices in branch_set (ordered by highest degree in cand, tie by weight)
        while (branch_set) {
            // Pick best vertex v in branch_set to branch on
            int best_v = -1;
            int best_deg = -1;
            i64 best_vw = -1;
            u64 t = branch_set;
            while (t) {
                int v = __builtin_ctzll(t);
                t &= t - 1;
                int deg = __builtin_popcountll(adj[v] & cand);
                if (deg > best_deg || (deg == best_deg && w[v] > best_vw)) {
                    best_deg = deg;
                    best_vw = w[v];
                    best_v = v;
                }
            }

            branch_set ^= (1ULL << best_v);
            cand ^= (1ULL << best_v);

            // Include best_v
            dfs(cand & ~adj[best_v], cur_w + w[best_v], cur_mask | (1ULL << best_v));

            // Exclude best_v: continue loop with remaining branch_set and reduced cand
            // Quick check if remaining cand can even beat updated best_w
            if (!branch_set) break;
        }
    }

    std::vector<int> solve_component(const std::vector<int> &nodes,
                                     const std::vector<std::vector<int>> &full_adj,
                                     const std::vector<i64> &full_w) {
        int m = (int)nodes.size();
        // Sort component nodes by decreasing weight (then decreasing degree)
        std::vector<int> order = nodes;
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (full_w[a] != full_w[b]) return full_w[a] > full_w[b];
            return full_adj[a].size() > full_adj[b].size();
        });

        int max_id = 0;
        for (int u : order) if (u > max_id) max_id = u;
        std::vector<int> pos(max_id + 1, -1);
        for (int i = 0; i < m; ++i) pos[order[i]] = i;

        n = m;
        for (int i = 0; i < m; ++i) {
            w[i] = full_w[order[i]];
            u64 mask = 0;
            for (int nb : full_adj[order[i]]) {
                if (nb <= max_id && pos[nb] >= 0) {
                    mask |= (1ULL << pos[nb]);
                }
            }
            adj[i] = mask;
        }

        u64 active = (m == 64) ? ~0ULL : ((1ULL << m) - 1ULL);
        u64 forced = 0;
        i64 forced_w = 0;

        // Exact root reductions (simplicial/weight-domination + neighborhood dominance)
        bool changed = true;
        while (changed && active) {
            changed = false;
            u64 t = active;
            while (t) {
                int u = __builtin_ctzll(t);
                t &= t - 1;
                if (!(active & (1ULL << u))) continue;
                u64 nu = adj[u] & active;
                if (nu == 0) {
                    forced |= (1ULL << u);
                    forced_w += w[u];
                    active ^= (1ULL << u);
                    changed = true;
                    continue;
                }
                // Check w[u] >= sum_{v in N(u)} w[v]
                i64 nsum = 0;
                u64 nt = nu;
                while (nt) {
                    int v = __builtin_ctzll(nt);
                    nt &= nt - 1;
                    nsum += w[v];
                }
                if (w[u] >= nsum) {
                    forced |= (1ULL << u);
                    forced_w += w[u];
                    active &= ~(nu | (1ULL << u));
                    changed = true;
                    continue;
                }
                // Neighborhood dominance: if N[u] subset N[v] and w[u] >= w[v], remove v
                u64 nu_closed = nu | (1ULL << u);
                u64 nt2 = nu;
                while (nt2) {
                    int v = __builtin_ctzll(nt2);
                    nt2 &= nt2 - 1;
                    if (w[u] >= w[v]) {
                        u64 nv_closed = (adj[v] & active) | (1ULL << v);
                        if ((nu_closed & ~nv_closed) == 0) {
                            active ^= (1ULL << v);
                            changed = true;
                        }
                    }
                }
            }
        }

        best_w = forced_w;
        best_mask = forced;

        if (active) {
            // Initialize heuristic on active subgraph
            best_w = 0;
            best_mask = 0;
            init_heuristic(active);
            dfs(active, 0, 0);
            best_mask |= forced;
            best_w += forced_w;
        }

        std::vector<int> res;
        u64 bm = best_mask;
        while (bm) {
            int i = __builtin_ctzll(bm);
            bm &= bm - 1;
            res.push_back(order[i]);
        }
        return res;
    }
};

static PyObject *solve_mwis(PyObject *self, PyObject *args) {
    PyObject *adj_obj, *weights_obj;
    if (!PyArg_ParseTuple(args, "OO", &adj_obj, &weights_obj)) {
        return NULL;
    }

    PyObject *adj_seq = PySequence_Fast(adj_obj, "adj_matrix must be a sequence");
    PyObject *w_seq = PySequence_Fast(weights_obj, "weights must be a sequence");
    if (!adj_seq || !w_seq) {
        Py_XDECREF(adj_seq);
        Py_XDECREF(w_seq);
        return NULL;
    }

    Py_ssize_t n = PySequence_Fast_GET_SIZE(adj_seq);
    if (n == 0) {
        Py_DECREF(adj_seq);
        Py_DECREF(w_seq);
        return PyList_New(0);
    }

    PyObject **adj_rows = PySequence_Fast_ITEMS(adj_seq);
    PyObject **w_items = PySequence_Fast_ITEMS(w_seq);

    std::vector<i64> weights(n);
    std::vector<uint8_t> keep(n, 0);
    for (Py_ssize_t i = 0; i < n; ++i) {
        weights[i] = PyLong_AsLongLong(w_items[i]);
        if (weights[i] == -1 && PyErr_Occurred()) {
            Py_DECREF(adj_seq);
            Py_DECREF(w_seq);
            return NULL;
        }
        if (weights[i] > 0) keep[i] = 1;
    }

    std::vector<std::vector<int>> adj(n);
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (!keep[i]) continue;
        PyObject *row = adj_rows[i];
        if (PyList_CheckExact(row)) {
            PyObject **ritems = ((PyListObject *)row)->ob_item;
            for (Py_ssize_t j = i + 1; j < n; ++j) {
                if (!keep[j]) continue;
                if (PyLong_AsLong(ritems[j])) {
                    adj[i].push_back((int)j);
                    adj[j].push_back((int)i);
                }
            }
        } else {
            PyObject *rseq = PySequence_Fast(row, "row must be a sequence");
            if (!rseq) { Py_DECREF(adj_seq); Py_DECREF(w_seq); return NULL; }
            PyObject **ritems = PySequence_Fast_ITEMS(rseq);
            for (Py_ssize_t j = i + 1; j < n; ++j) {
                if (!keep[j]) continue;
                if (PyLong_AsLong(ritems[j])) {
                    adj[i].push_back((int)j);
                    adj[j].push_back((int)i);
                }
            }
            Py_DECREF(rseq);
        }
    }
    Py_DECREF(adj_seq);
    Py_DECREF(w_seq);

    // Connected components decomposition
    std::vector<uint8_t> visited(n, 0);
    std::vector<int> solution;
    std::vector<int> queue;
    queue.reserve(n);

    for (int i = 0; i < (int)n; ++i) {
        if (!keep[i] || visited[i]) continue;
        if (adj[i].empty()) {
            visited[i] = 1;
            solution.push_back(i);
            continue;
        }
        queue.clear();
        queue.push_back(i);
        visited[i] = 1;
        for (size_t qh = 0; qh < queue.size(); ++qh) {
            int u = queue[qh];
            for (int v : adj[u]) {
                if (!visited[v]) {
                    visited[v] = 1;
                    queue.push_back(v);
                }
            }
        }
        if (queue.size() > 64) {
            // Return None to signal Python fallback (CP-SAT) for huge components > 64
            Py_RETURN_NONE;
        }
        Solver64 solver;
        auto comp_sol = solver.solve_component(queue, adj, weights);
        solution.insert(solution.end(), comp_sol.begin(), comp_sol.end());
    }

    std::sort(solution.begin(), solution.end());
    PyObject *res = PyList_New((Py_ssize_t)solution.size());
    if (!res) return NULL;
    for (size_t i = 0; i < solution.size(); ++i) {
        PyList_SET_ITEM(res, (Py_ssize_t)i, PyLong_FromLong(solution[i]));
    }
    return res;
}

static PyMethodDef MWISMethods[] = {
    {"solve_mwis", solve_mwis, METH_VARARGS, "Exact bitmask B&B MWIS solver with dual clique cover"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef mwismodule = {
    PyModuleDef_HEAD_INIT,
    "_mwis_ext",
    NULL,
    -1,
    MWISMethods
};

PyMODINIT_FUNC PyInit__mwis_ext(void) {
    return PyModule_Create(&mwismodule);
}
