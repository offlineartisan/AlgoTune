#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>

struct MaxCliqueSolver {
    int m;
    uint64_t adj[64];
    uint64_t best_clique;
    int best_size;

    // Color-sort P using greedy bitset coloring (Tomita BBMC)
    void expand(uint64_t P, uint64_t C, int csize) {
        if (P == 0) {
            if (csize > best_size) {
                best_size = csize;
                best_clique = C;
            }
            return;
        }
        if (csize + __builtin_popcountll(P) <= best_size) return;

        // Greedy sequential coloring of P to get order & color upper bounds
        int verts[64];
        int col[64];
        int cnt = 0;
        uint64_t U = P;
        int color = 0;
        while (U) {
            ++color;
            uint64_t Q = U;
            while (Q) {
                int v = __builtin_ctzll(Q);
                Q &= ~(1ULL << v);
                Q &= ~adj[v];
                U &= ~(1ULL << v);
                verts[cnt] = v;
                col[cnt] = color;
                ++cnt;
            }
        }

        for (int i = cnt - 1; i >= 0; --i) {
            if (csize + col[i] <= best_size) return;
            int v = verts[i];
            uint64_t Pv = P & adj[v];
            if (Pv) {
                expand(Pv, C | (1ULL << v), csize + 1);
            } else if (csize + 1 > best_size) {
                best_size = csize + 1;
                best_clique = C | (1ULL << v);
            }
            P &= ~(1ULL << v);
        }
    }
};

struct ColorSolver {
    int m;
    uint64_t adj[64];
    int target_k;
    int colors[64];
    int64_t nodes;
    int64_t max_nodes;
    bool aborted;

    bool dfs(uint64_t uncolored, int max_used, const uint32_t* used_mask) {
        if (uncolored == 0) return true;
        if (++nodes > max_nodes) {
            aborted = true;
            return false;
        }

        // Select vertex with smallest available color set (tie-break by highest uncolored degree)
        int limit_k = (max_used + 2 < target_k) ? (max_used + 2) : target_k;
        uint32_t full_mask = (limit_k >= 32) ? 0xFFFFFFFFu : ((1u << limit_k) - 1u);

        int best_v = -1;
        int best_avail_cnt = 100;
        int best_deg = -1;
        uint32_t best_avail = 0;

        uint64_t tmp = uncolored;
        while (tmp) {
            int v = __builtin_ctzll(tmp);
            tmp &= tmp - 1;
            uint32_t avail = full_mask & ~used_mask[v];
            if (avail == 0) return false; // Domain wipeout!
            int ac = __builtin_popcount(avail);
            if (ac == 1) {
                best_v = v;
                best_avail = avail;
                best_avail_cnt = 1;
                break;
            }
            if (ac < best_avail_cnt) {
                best_avail_cnt = ac;
                best_v = v;
                best_avail = avail;
                best_deg = __builtin_popcountll(adj[v] & uncolored);
            } else if (ac == best_avail_cnt) {
                int deg = __builtin_popcountll(adj[v] & uncolored);
                if (deg > best_deg) {
                    best_deg = deg;
                    best_v = v;
                    best_avail = avail;
                }
            }
        }

        uint64_t next_unc = uncolored & ~(1ULL << best_v);
        uint64_t nbrs = adj[best_v] & next_unc;

        uint32_t next_used[64];
        // Try available colors
        uint32_t av = best_avail;
        while (av) {
            int c = __builtin_ctz(av);
            av &= av - 1;
            int nmax = (c > max_used) ? c : max_used;
            int nlim = (nmax + 2 < target_k) ? (nmax + 2) : target_k;
            uint32_t nfull = (nlim >= 32) ? 0xFFFFFFFFu : ((1u << nlim) - 1u);

            std::memcpy(next_used, used_mask, sizeof(uint32_t) * m);
            uint32_t cbit = 1u << c;
            bool ok = true;
            uint64_t nb = nbrs;
            while (nb) {
                int u = __builtin_ctzll(nb);
                nb &= nb - 1;
                uint32_t nu = next_used[u] | cbit;
                next_used[u] = nu;
                if ((nfull & ~nu) == 0) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;

            colors[best_v] = c;
            if (dfs(next_unc, nmax, next_used)) return true;
            if (aborted) return false;
        }
        return false;
    }
};

// DSATUR heuristic coloring (returns number of colors used)
static int dsatur_heuristic(int m, const uint64_t* adj, int* out_colors, const int* init_order) {
    uint64_t uncolored = (m == 64) ? ~0ULL : ((1ULL << m) - 1ULL);
    uint32_t used_mask[64];
    std::memset(used_mask, 0, sizeof(uint32_t) * m);
    int max_c = -1;

    while (uncolored) {
        int best_v = -1;
        int best_sat = -1;
        int best_deg = -1;
        for (int idx = 0; idx < m; ++idx) {
            int v = init_order[idx];
            if (!(uncolored & (1ULL << v))) continue;
            int sat = __builtin_popcount(used_mask[v]);
            if (sat > best_sat) {
                best_sat = sat;
                best_deg = __builtin_popcountll(adj[v] & uncolored);
                best_v = v;
            } else if (sat == best_sat) {
                int deg = __builtin_popcountll(adj[v] & uncolored);
                if (deg > best_deg) {
                    best_deg = deg;
                    best_v = v;
                }
            }
        }
        int c = __builtin_ctz(~used_mask[best_v]);
        out_colors[best_v] = c;
        if (c > max_c) max_c = c;
        uncolored &= ~(1ULL << best_v);
        uint64_t nb = adj[best_v] & uncolored;
        uint32_t cbit = 1u << c;
        while (nb) {
            int u = __builtin_ctzll(nb);
            nb &= nb - 1;
            used_mask[u] |= cbit;
        }
    }
    return max_c + 1;
}

static PyObject* solve_coloring(PyObject* self, PyObject* args) {
    PyObject* adj_obj;
    if (!PyArg_ParseTuple(args, "O", &adj_obj)) return nullptr;

    PyObject* rows = PySequence_Fast(adj_obj, "expected 2d sequence");
    if (!rows) return nullptr;
    int n = (int)PySequence_Fast_GET_SIZE(rows);
    if (n == 0) {
        Py_DECREF(rows);
        return PyList_New(0);
    }
    if (n > 64) {
        Py_DECREF(rows);
        Py_RETURN_NONE; // fallback to CP-SAT
    }

    uint64_t orig_adj[64];
    std::memset(orig_adj, 0, sizeof(orig_adj));
    PyObject** ritems = PySequence_Fast_ITEMS(rows);
    for (int i = 0; i < n; ++i) {
        PyObject* row = PySequence_Fast(ritems[i], "expected row");
        if (!row) { Py_DECREF(rows); return nullptr; }
        PyObject** cells = PySequence_Fast_ITEMS(row);
        uint64_t mask = 0;
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            PyObject* it = cells[j];
            long val = PyLong_CheckExact(it) ? PyLong_AsLong(it) : PyObject_IsTrue(it);
            if (val) mask |= (1ULL << j);
        }
        orig_adj[i] = mask;
        Py_DECREF(row);
    }
    Py_DECREF(rows);
    // Ensure symmetry
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            if ((orig_adj[i] & (1ULL << j)) || (orig_adj[j] & (1ULL << i))) {
                orig_adj[i] |= (1ULL << j);
                orig_adj[j] |= (1ULL << i);
            }
        }
    }

    // Dominator preprocessing
    int dom[64];
    for (int i = 0; i < n; ++i) dom[i] = i;
    uint64_t active = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);
    bool changed = true;
    while (changed) {
        changed = false;
        for (int u = 0; u < n; ++u) {
            if (!(active & (1ULL << u))) continue;
            uint64_t nu = orig_adj[u] & active;
            for (int v = u + 1; v < n; ++v) {
                if (!(active & (1ULL << v))) continue;
                uint64_t nv = orig_adj[v] & active;
                if ((nu & ~nv) == 0) {
                    active &= ~(1ULL << u);
                    dom[u] = v;
                    changed = true;
                    break;
                } else if ((nv & ~nu) == 0) {
                    active &= ~(1ULL << v);
                    dom[v] = u;
                    changed = true;
                }
            }
        }
    }

    // Compress active vertices sorted by degree descending
    int act_list[64];
    int m = 0;
    for (int i = 0; i < n; ++i) {
        if (active & (1ULL << i)) act_list[m++] = i;
    }
    std::sort(act_list, act_list + m, [&](int a, int b) {
        return __builtin_popcountll(orig_adj[a] & active) > __builtin_popcountll(orig_adj[b] & active);
    });
    int orig_to_red[64];
    std::memset(orig_to_red, -1, sizeof(orig_to_red));
    for (int i = 0; i < m; ++i) orig_to_red[act_list[i]] = i;

    uint64_t adj[64];
    std::memset(adj, 0, sizeof(adj));
    for (int i = 0; i < m; ++i) {
        uint64_t nb = orig_adj[act_list[i]] & active;
        uint64_t rmask = 0;
        while (nb) {
            int j = __builtin_ctzll(nb);
            nb &= nb - 1;
            rmask |= (1ULL << orig_to_red[j]);
        }
        adj[i] = rmask;
    }

    // Handle trivial reduced graph (m <= 1)
    int best_colors[64];
    if (m <= 1) {
        best_colors[0] = 0;
    } else {
        // 1. Exact maximum clique via Tomita BBMC
        MaxCliqueSolver mc;
        mc.m = m;
        std::memcpy(mc.adj, adj, sizeof(adj));
        mc.best_clique = 0;
        mc.best_size = 0;
        uint64_t all_m = (m == 64) ? ~0ULL : ((1ULL << m) - 1ULL);
        mc.expand(all_m, 0ULL, 0);
        int lb = mc.best_size;
        uint64_t clique_mask = mc.best_clique;

        // 2. DSATUR upper bound (try default + a few rotated tie-break orders)
        int order[64];
        for (int i = 0; i < m; ++i) order[i] = i;
        int ub = dsatur_heuristic(m, adj, best_colors, order);
        if (ub > lb) {
            int cand[64];
            uint32_t rng = 123456789u;
            for (int trial = 0; trial < 12 && ub > lb; ++trial) {
                for (int i = m - 1; i > 0; --i) {
                    rng = rng * 1664525u + 1013904223u;
                    int j = rng % (i + 1);
                    std::swap(order[i], order[j]);
                }
                int k = dsatur_heuristic(m, adj, cand, order);
                if (k < ub) {
                    ub = k;
                    std::memcpy(best_colors, cand, sizeof(int) * m);
                }
            }
        }

        // 3. Exact B&B testing k = ub - 1, ub - 2, ... down to lb
        if (ub > lb) {
            ColorSolver cs;
            cs.m = m;
            std::memcpy(cs.adj, adj, sizeof(adj));
            cs.max_nodes = 5000000;

            uint32_t init_used[64];
            std::memset(init_used, 0, sizeof(uint32_t) * m);
            uint64_t init_unc = all_m & ~clique_mask;
            int q_color = 0;
            uint64_t qm = clique_mask;
            while (qm) {
                int v = __builtin_ctzll(qm);
                qm &= qm - 1;
                cs.colors[v] = q_color;
                uint64_t nb = adj[v] & init_unc;
                uint32_t cbit = 1u << q_color;
                while (nb) {
                    int u = __builtin_ctzll(nb);
                    nb &= nb - 1;
                    init_used[u] |= cbit;
                }
                ++q_color;
            }

            while (ub > lb) {
                cs.target_k = ub - 1;
                cs.nodes = 0;
                cs.aborted = false;
                bool found = cs.dfs(init_unc, lb - 1, init_used);
                if (cs.aborted) {
                    Py_RETURN_NONE; // fallback to CP-SAT
                }
                if (found) {
                    ub = cs.target_k;
                    std::memcpy(best_colors, cs.colors, sizeof(int) * m);
                } else {
                    break; // Proven optimal: cannot color with ub - 1!
                }
            }
        }
    }

    // Map back through dominator chain to original vertices, 1-indexed
    PyObject* out = PyList_New(n);
    for (int v = 0; v < n; ++v) {
        int root = v;
        while (dom[root] != root) root = dom[root];
        int c = best_colors[orig_to_red[root]] + 1;
        PyList_SET_ITEM(out, v, PyLong_FromLong(c));
    }
    return out;
}

static PyMethodDef methods[] = {
    {"solve_coloring", solve_coloring, METH_VARARGS, "Exact bitset graph coloring"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_gc_ext", nullptr, -1, methods
};

PyMODINIT_FUNC PyInit__gc_ext(void) {
    return PyModule_Create(&moduledef);
}
