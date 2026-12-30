#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>

// Ultra-fast bit-parallel Tomita MCS / San Segundo BBMC maximum clique solver.
// Specialized paths for N <= 64 (single uint64_t), N <= 128 (two uint64_t), and general N.

struct Solver64 {
    int n;
    uint64_t adj[64];
    int orig[64];
    int cur[64];
    int best[64];
    int best_sz;

    void expand(uint64_t P, int cur_sz) {
        if (!P) {
            if (cur_sz > best_sz) {
                best_sz = cur_sz;
                std::memcpy(best, cur, cur_sz * sizeof(int));
            }
            return;
        }
        int pc = __builtin_popcountll(P);
        if (cur_sz + pc <= best_sz) return;

        int max_k = best_sz - cur_sz; // vertices with color <= max_k cannot improve best_sz
        uint64_t col_sets[65];
        int order[64];
        int color[64];
        int ord_len = 0;

        uint64_t U = P;
        int k = 0;
        while (U) {
            ++k;
            uint64_t Q = U;
            uint64_t ck = 0;
            while (Q) {
                int v = __builtin_ctzll(Q);
                uint64_t bit = 1ULL << v;
                U ^= bit;
                Q &= ~adj[v];
                Q &= ~bit;
                if (k <= max_k) {
                    ck |= bit;
                    order[ord_len] = v;
                    color[ord_len] = k;
                    ++ord_len;
                } else {
                    // Try recoloring v into some k1 in [1..max_k] if it has <= 1 neighbor in col_sets[k1]
                    bool recolored = false;
                    if (max_k >= 2) {
                        uint64_t nv = adj[v];
                        for (int k1 = 1; k1 <= max_k; ++k1) {
                            uint64_t inter = nv & col_sets[k1];
                            if (inter == 0) {
                                col_sets[k1] |= bit;
                                recolored = true;
                                break;
                            }
                            if ((inter & (inter - 1)) == 0) {
                                int w = __builtin_ctzll(inter);
                                uint64_t nw = adj[w];
                                for (int k2 = k1 + 1; k2 <= max_k; ++k2) {
                                    if ((nw & col_sets[k2]) == 0) {
                                        col_sets[k1] = (col_sets[k1] ^ inter) | bit;
                                        col_sets[k2] |= inter;
                                        recolored = true;
                                        break;
                                    }
                                }
                                if (recolored) break;
                            }
                        }
                    }
                    if (!recolored) {
                        ck |= bit;
                        order[ord_len] = v;
                        color[ord_len] = k;
                        ++ord_len;
                    }
                }
            }
            col_sets[k] = ck;
        }

        // Branch from highest color down; stop when color[i] <= best_sz - cur_sz
        uint64_t P_rem = P;
        for (int i = ord_len - 1; i >= 0; --i) {
            if (cur_sz + color[i] <= best_sz) break;
            int v = order[i];
            uint64_t bit = 1ULL << v;
            P_rem ^= bit;
            cur[cur_sz] = v;
            uint64_t next_P = P_rem & adj[v];
            if (!next_P) {
                if (cur_sz + 1 > best_sz) {
                    best_sz = cur_sz + 1;
                    std::memcpy(best, cur, best_sz * sizeof(int));
                }
            } else if (cur_sz + 1 + __builtin_popcountll(next_P) > best_sz) {
                expand(next_P, cur_sz + 1);
            }
        }
    }

    void solve(int N, const std::vector<uint64_t>& raw_adj) {
        n = N;
        best_sz = 0;
        if (n == 0) return;

        // Initial degeneracy ordering (min-degree last -> highest core first)
        uint64_t rem = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);
        int perm[64];
        for (int pos = n - 1; pos >= 0; --pos) {
            int best_v = -1, min_d = 1000;
            uint64_t t = rem;
            while (t) {
                int v = __builtin_ctzll(t);
                t &= t - 1;
                int d = __builtin_popcountll(raw_adj[v] & rem);
                if (d < min_d) {
                    min_d = d;
                    best_v = v;
                }
            }
            perm[pos] = best_v;
            rem ^= (1ULL << best_v);
        }

        // Reorder graph so perm[0] is index 0, etc.
        int inv[64];
        for (int i = 0; i < n; ++i) {
            orig[i] = perm[i];
            inv[perm[i]] = i;
            adj[i] = 0ULL;
        }
        for (int i = 0; i < n; ++i) {
            uint64_t row = raw_adj[perm[i]];
            uint64_t new_row = 0;
            while (row) {
                int u = __builtin_ctzll(row);
                row &= row - 1;
                new_row |= (1ULL << inv[u]);
            }
            adj[i] = new_row;
        }

        // Fast greedy heuristic from top few vertices to seed best_sz
        for (int start = 0; start < std::min(n, 8); ++start) {
            int csz = 0;
            int tmp[64];
            uint64_t cand = adj[start];
            tmp[csz++] = start;
            while (cand) {
                int v = __builtin_ctzll(cand);
                tmp[csz++] = v;
                cand &= adj[v];
            }
            if (csz > best_sz) {
                best_sz = csz;
                std::memcpy(best, tmp, csz * sizeof(int));
            }
        }

        uint64_t all = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);
        expand(all, 0);
    }
};

struct SolverGen {
    int n, W;
    std::vector<uint64_t> adj;
    std::vector<int> orig;
    std::vector<int> cur, best;
    int best_sz;

    inline int popcnt(const uint64_t* a) const {
        int s = 0;
        for (int w = 0; w < W; ++w) s += __builtin_popcountll(a[w]);
        return s;
    }

    inline bool is_empty(const uint64_t* a) const {
        uint64_t x = 0;
        for (int w = 0; w < W; ++w) x |= a[w];
        return x == 0;
    }

    inline int first_bit(const uint64_t* a) const {
        for (int w = 0; w < W; ++w) {
            if (a[w]) return (w << 6) + __builtin_ctzll(a[w]);
        }
        return -1;
    }

    void expand(const uint64_t* P, int cur_sz) {
        int pc = popcnt(P);
        if (pc == 0) {
            if (cur_sz > best_sz) {
                best_sz = cur_sz;
                best.assign(cur.begin(), cur.begin() + cur_sz);
            }
            return;
        }
        if (cur_sz + pc <= best_sz) return;

        int max_k = best_sz - cur_sz;
        std::vector<uint64_t> U(P, P + W);
        std::vector<uint64_t> Q(W);
        std::vector<int> order;
        std::vector<int> color;
        order.reserve(pc);
        color.reserve(pc);
        std::vector<uint64_t> col_sets;
        if (max_k > 0) col_sets.assign((size_t)(max_k + 1) * W, 0ULL);

        int k = 0;
        while (!is_empty(U.data())) {
            ++k;
            std::memcpy(Q.data(), U.data(), W * sizeof(uint64_t));
            int v;
            while ((v = first_bit(Q.data())) >= 0) {
                int vw = v >> 6;
                uint64_t vb = 1ULL << (v & 63);
                U[vw] ^= vb;
                const uint64_t* av = &adj[(size_t)v * W];
                for (int w = 0; w < W; ++w) Q[w] &= ~av[w];
                Q[vw] &= ~vb;

                if (k <= max_k) {
                    col_sets[(size_t)k * W + vw] |= vb;
                    order.push_back(v);
                    color.push_back(k);
                } else {
                    bool recolored = false;
                    if (max_k >= 2) {
                        for (int k1 = 1; k1 <= max_k; ++k1) {
                            const uint64_t* cs1 = &col_sets[(size_t)k1 * W];
                            int hit_cnt = 0, hit_v = -1;
                            for (int w = 0; w < W; ++w) {
                                uint64_t inter = av[w] & cs1[w];
                                if (inter) {
                                    int c = __builtin_popcountll(inter);
                                    hit_cnt += c;
                                    if (hit_cnt > 1) break;
                                    hit_v = (w << 6) + __builtin_ctzll(inter);
                                }
                            }
                            if (hit_cnt == 0) {
                                col_sets[(size_t)k1 * W + vw] |= vb;
                                recolored = true;
                                break;
                            }
                            if (hit_cnt == 1) {
                                const uint64_t* aw = &adj[(size_t)hit_v * W];
                                for (int k2 = k1 + 1; k2 <= max_k; ++k2) {
                                    const uint64_t* cs2 = &col_sets[(size_t)k2 * W];
                                    uint64_t any = 0;
                                    for (int w = 0; w < W; ++w) any |= (aw[w] & cs2[w]);
                                    if (!any) {
                                        int hw = hit_v >> 6;
                                        uint64_t hb = 1ULL << (hit_v & 63);
                                        col_sets[(size_t)k1 * W + hw] ^= hb;
                                        col_sets[(size_t)k1 * W + vw] |= vb;
                                        col_sets[(size_t)k2 * W + hw] |= hb;
                                        recolored = true;
                                        break;
                                    }
                                }
                                if (recolored) break;
                            }
                        }
                    }
                    if (!recolored) {
                        order.push_back(v);
                        color.push_back(k);
                    }
                }
            }
        }

        std::vector<uint64_t> P_rem(P, P + W);
        std::vector<uint64_t> next_P(W);
        for (int i = (int)order.size() - 1; i >= 0; --i) {
            if (cur_sz + color[i] <= best_sz) break;
            int v = order[i];
            P_rem[v >> 6] ^= (1ULL << (v & 63));
            cur[cur_sz] = v;
            const uint64_t* av = &adj[(size_t)v * W];
            int npc = 0;
            for (int w = 0; w < W; ++w) {
                next_P[w] = P_rem[w] & av[w];
                npc += __builtin_popcountll(next_P[w]);
            }
            if (npc == 0) {
                if (cur_sz + 1 > best_sz) {
                    best_sz = cur_sz + 1;
                    best.assign(cur.begin(), cur.begin() + best_sz);
                }
            } else if (cur_sz + 1 + npc > best_sz) {
                expand(next_P.data(), cur_sz + 1);
            }
        }
    }

    void solve(int N, const std::vector<uint64_t>& raw_adj) {
        n = N;
        W = (n + 63) >> 6;
        best_sz = 0;
        best.clear();
        cur.resize(n);
        if (n == 0) return;

        // Degeneracy ordering
        std::vector<int> deg(n, 0);
        std::vector<uint8_t> alive(n, 1);
        for (int i = 0; i < n; ++i) {
            int d = 0;
            for (int w = 0; w < W; ++w) d += __builtin_popcountll(raw_adj[(size_t)i * W + w]);
            deg[i] = d;
        }
        std::vector<int> perm(n);
        for (int pos = n - 1; pos >= 0; --pos) {
            int best_v = -1, min_d = n + 1;
            for (int v = 0; v < n; ++v) {
                if (alive[v] && deg[v] < min_d) {
                    min_d = deg[v];
                    best_v = v;
                }
            }
            perm[pos] = best_v;
            alive[best_v] = 0;
            const uint64_t* ab = &raw_adj[(size_t)best_v * W];
            for (int w = 0; w < W; ++w) {
                uint64_t m = ab[w];
                while (m) {
                    int u = (w << 6) + __builtin_ctzll(m);
                    m &= m - 1;
                    if (alive[u]) deg[u]--;
                }
            }
        }

        orig.resize(n);
        std::vector<int> inv(n);
        for (int i = 0; i < n; ++i) {
            orig[i] = perm[i];
            inv[perm[i]] = i;
        }
        adj.assign((size_t)n * W, 0ULL);
        for (int i = 0; i < n; ++i) {
            const uint64_t* row = &raw_adj[(size_t)perm[i] * W];
            uint64_t* dst = &adj[(size_t)i * W];
            for (int w = 0; w < W; ++w) {
                uint64_t m = row[w];
                while (m) {
                    int u = (w << 6) + __builtin_ctzll(m);
                    m &= m - 1;
                    int nu = inv[u];
                    dst[nu >> 6] |= (1ULL << (nu & 63));
                }
            }
        }

        // Greedy seed
        std::vector<uint64_t> cand(W);
        for (int s = 0; s < std::min(n, 8); ++s) {
            int csz = 0;
            cur[csz++] = s;
            std::memcpy(cand.data(), &adj[(size_t)s * W], W * sizeof(uint64_t));
            int v;
            while ((v = first_bit(cand.data())) >= 0) {
                cur[csz++] = v;
                const uint64_t* av = &adj[(size_t)v * W];
                for (int w = 0; w < W; ++w) cand[w] &= av[w];
            }
            if (csz > best_sz) {
                best_sz = csz;
                best.assign(cur.begin(), cur.begin() + csz);
            }
        }

        std::vector<uint64_t> all(W, ~0ULL);
        if (n & 63) all[W - 1] = (1ULL << (n & 63)) - 1ULL;
        expand(all.data(), 0);
    }
};

static PyObject* solve_max_clique(PyObject* self, PyObject* args) {
    PyObject* mat_obj;
    if (!PyArg_ParseTuple(args, "O", &mat_obj)) return nullptr;
    if (!PyList_Check(mat_obj)) Py_RETURN_NONE;
    int n = (int)PyList_GET_SIZE(mat_obj);
    if (n == 0) return PyList_New(0);

    PyObject** rows = ((PyListObject*)mat_obj)->ob_item;

    if (n <= 64) {
        std::vector<uint64_t> raw_adj(n, 0ULL);
        for (int i = 0; i < n; ++i) {
            PyObject* row = rows[i];
            if (!PyList_CheckExact(row) || PyList_GET_SIZE(row) != n) Py_RETURN_NONE;
            PyObject** cells = ((PyListObject*)row)->ob_item;
            uint64_t mask = 0ULL;
            for (int j = 0; j < n; ++j) {
                if (j != i && PyObject_IsTrue(cells[j]) == 1) {
                    mask |= (1ULL << j);
                }
            }
            raw_adj[i] = mask;
        }
        // Symmetrize intersection (a clique requires both adj[i][j] and adj[j][i])
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                bool e = ((raw_adj[i] >> j) & 1ULL) && ((raw_adj[j] >> i) & 1ULL);
                if (!e) {
                    raw_adj[i] &= ~(1ULL << j);
                    raw_adj[j] &= ~(1ULL << i);
                }
            }
        }
        Solver64 solver;
        solver.solve(n, raw_adj);
        std::vector<int> ans(solver.best_sz);
        for (int i = 0; i < solver.best_sz; ++i) ans[i] = solver.orig[solver.best[i]];
        std::sort(ans.begin(), ans.end());
        PyObject* res = PyList_New(solver.best_sz);
        for (int i = 0; i < solver.best_sz; ++i) PyList_SET_ITEM(res, i, PyLong_FromLong(ans[i]));
        return res;
    } else {
        int W = (n + 63) >> 6;
        std::vector<uint64_t> raw_adj((size_t)n * W, 0ULL);
        for (int i = 0; i < n; ++i) {
            PyObject* row = rows[i];
            if (!PyList_CheckExact(row) || PyList_GET_SIZE(row) != n) Py_RETURN_NONE;
            PyObject** cells = ((PyListObject*)row)->ob_item;
            uint64_t* dst = &raw_adj[(size_t)i * W];
            for (int j = i + 1; j < n; ++j) {
                if (PyObject_IsTrue(cells[j]) == 1) {
                    dst[j >> 6] |= (1ULL << (j & 63));
                    raw_adj[(size_t)j * W + (i >> 6)] |= (1ULL << (i & 63));
                }
            }
        }
        SolverGen solver;
        solver.solve(n, raw_adj);
        std::vector<int> ans(solver.best_sz);
        for (int i = 0; i < solver.best_sz; ++i) ans[i] = solver.orig[solver.best[i]];
        std::sort(ans.begin(), ans.end());
        PyObject* res = PyList_New(solver.best_sz);
        for (int i = 0; i < solver.best_sz; ++i) PyList_SET_ITEM(res, i, PyLong_FromLong(ans[i]));
        return res;
    }
}

static PyMethodDef Methods[] = {
    {"solve_max_clique", solve_max_clique, METH_VARARGS, "Bit-parallel Tomita MCS / BBMC max clique"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_mc_ext", nullptr, -1, Methods
};

PyMODINIT_FUNC PyInit__mc_ext(void) {
    return PyModule_Create(&moduledef);
}
