#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>

// Minimum Vertex Cover = complement of Maximum Clique in the complement graph G_bar.
// Ultra-fast specialized bit-parallel Tomita MCS / BBMC for N <= 64, N <= 128, and general N.

struct B128 {
    uint64_t a, b;
    inline bool empty() const { return (a | b) == 0; }
    inline int popcnt() const { return __builtin_popcountll(a) + __builtin_popcountll(b); }
    inline int ctz() const { return a ? __builtin_ctzll(a) : (64 + __builtin_ctzll(b)); }
    inline B128 operator&(const B128& o) const { return {a & o.a, b & o.b}; }
    inline B128 operator|(const B128& o) const { return {a | o.a, b | o.b}; }
    inline B128 operator~() const { return {~a, ~b}; }
    inline void set(int v) { if (v < 64) a |= (1ULL << v); else b |= (1ULL << (v - 64)); }
    inline void clr(int v) { if (v < 64) a &= ~(1ULL << v); else b &= ~(1ULL << (v - 64)); }
    inline bool get(int v) const { return v < 64 ? ((a >> v) & 1ULL) : ((b >> (v - 64)) & 1ULL); }
};

struct Solver128 {
    int n;
    B128 adj[128];
    int orig[128];
    int cur[128];
    int best[128];
    int best_sz;

    void expand(B128 P, int cur_sz) {
        if (P.empty()) {
            if (cur_sz > best_sz) {
                best_sz = cur_sz;
                std::memcpy(best, cur, cur_sz * sizeof(int));
            }
            return;
        }
        int pc = P.popcnt();
        if (cur_sz + pc <= best_sz) return;

        int max_k = best_sz - cur_sz;
        B128 col_sets[129];
        int order[128];
        int color[128];
        int ord_len = 0;

        B128 U = P;
        int k = 0;
        while (!U.empty()) {
            ++k;
            B128 Q = U;
            B128 ck = {0, 0};
            while (!Q.empty()) {
                int v = Q.ctz();
                U.clr(v);
                Q = {Q.a & ~adj[v].a, Q.b & ~adj[v].b};
                Q.clr(v);
                if (k <= max_k) {
                    ck.set(v);
                    order[ord_len] = v;
                    color[ord_len] = k;
                    ++ord_len;
                } else {
                    bool recolored = false;
                    if (max_k >= 2) {
                        const B128 nv = adj[v];
                        for (int k1 = 1; k1 <= max_k; ++k1) {
                            B128 inter = nv & col_sets[k1];
                            int ic = inter.popcnt();
                            if (ic == 0) {
                                col_sets[k1].set(v);
                                recolored = true;
                                break;
                            }
                            if (ic == 1) {
                                int w = inter.ctz();
                                const B128 nw = adj[w];
                                for (int k2 = k1 + 1; k2 <= max_k; ++k2) {
                                    if ((nw & col_sets[k2]).empty()) {
                                        col_sets[k1].clr(w);
                                        col_sets[k1].set(v);
                                        col_sets[k2].set(w);
                                        recolored = true;
                                        break;
                                    }
                                }
                                if (recolored) break;
                            }
                        }
                    }
                    if (!recolored) {
                        ck.set(v);
                        order[ord_len] = v;
                        color[ord_len] = k;
                        ++ord_len;
                    }
                }
            }
            col_sets[k] = ck;
        }

        B128 P_rem = P;
        for (int i = ord_len - 1; i >= 0; --i) {
            if (cur_sz + color[i] <= best_sz) break;
            int v = order[i];
            P_rem.clr(v);
            cur[cur_sz] = v;
            B128 next_P = P_rem & adj[v];
            if (next_P.empty()) {
                if (cur_sz + 1 > best_sz) {
                    best_sz = cur_sz + 1;
                    std::memcpy(best, cur, best_sz * sizeof(int));
                }
            } else if (cur_sz + 1 + next_P.popcnt() > best_sz) {
                expand(next_P, cur_sz + 1);
            }
        }
    }

    void solve(int N, const B128* raw_adj) {
        n = N;
        best_sz = 0;
        if (n == 0) return;

        B128 rem = {0, 0};
        for (int i = 0; i < n; ++i) rem.set(i);

        int perm[128];
        for (int pos = n - 1; pos >= 0; --pos) {
            int best_v = -1, min_d = 1000;
            B128 t = rem;
            while (!t.empty()) {
                int v = t.ctz();
                t.clr(v);
                int d = (raw_adj[v] & rem).popcnt();
                if (d < min_d) {
                    min_d = d;
                    best_v = v;
                }
            }
            perm[pos] = best_v;
            rem.clr(best_v);
        }

        int inv[128];
        for (int i = 0; i < n; ++i) {
            orig[i] = perm[i];
            inv[perm[i]] = i;
            adj[i] = {0, 0};
        }
        for (int i = 0; i < n; ++i) {
            B128 row = raw_adj[perm[i]];
            B128 nr = {0, 0};
            while (!row.empty()) {
                int u = row.ctz();
                row.clr(u);
                nr.set(inv[u]);
            }
            adj[i] = nr;
        }

        // Greedy initial MIS
        for (int s = 0; s < std::min(n, 8); ++s) {
            int csz = 0;
            int tmp[128];
            B128 cand = adj[s];
            tmp[csz++] = s;
            while (!cand.empty()) {
                int v = cand.ctz();
                tmp[csz++] = v;
                cand = cand & adj[v];
            }
            if (csz > best_sz) {
                best_sz = csz;
                std::memcpy(best, tmp, csz * sizeof(int));
            }
        }

        B128 all = {0, 0};
        for (int i = 0; i < n; ++i) all.set(i);
        expand(all, 0);
    }
};

struct SolverGen {
    int n, W;
    std::vector<uint64_t> adj;
    std::vector<int> orig, cur, best;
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
        for (int w = 0; w < W; ++w) if (a[w]) return (w << 6) + __builtin_ctzll(a[w]);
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
        std::vector<uint64_t> U(P, P + W), Q(W);
        std::vector<int> order, color;
        order.reserve(pc); color.reserve(pc);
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
                                    hit_cnt += __builtin_popcountll(inter);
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

        std::vector<uint64_t> P_rem(P, P + W), next_P(W);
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
        n = N; W = (n + 63) >> 6; best_sz = 0; best.clear(); cur.resize(n);
        if (n == 0) return;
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
            for (int v = 0; v < n; ++v) if (alive[v] && deg[v] < min_d) { min_d = deg[v]; best_v = v; }
            perm[pos] = best_v; alive[best_v] = 0;
            const uint64_t* ab = &raw_adj[(size_t)best_v * W];
            for (int w = 0; w < W; ++w) {
                uint64_t m = ab[w];
                while (m) { int u = (w << 6) + __builtin_ctzll(m); m &= m - 1; if (alive[u]) deg[u]--; }
            }
        }
        orig.resize(n); std::vector<int> inv(n);
        for (int i = 0; i < n; ++i) { orig[i] = perm[i]; inv[perm[i]] = i; }
        adj.assign((size_t)n * W, 0ULL);
        for (int i = 0; i < n; ++i) {
            const uint64_t* row = &raw_adj[(size_t)perm[i] * W];
            uint64_t* dst = &adj[(size_t)i * W];
            for (int w = 0; w < W; ++w) {
                uint64_t m = row[w];
                while (m) { int u = (w << 6) + __builtin_ctzll(m); m &= m - 1; int nu = inv[u]; dst[nu >> 6] |= (1ULL << (nu & 63)); }
            }
        }
        std::vector<uint64_t> cand(W);
        for (int s = 0; s < std::min(n, 8); ++s) {
            int csz = 0; cur[csz++] = s;
            std::memcpy(cand.data(), &adj[(size_t)s * W], W * sizeof(uint64_t));
            int v;
            while ((v = first_bit(cand.data())) >= 0) {
                cur[csz++] = v;
                const uint64_t* av = &adj[(size_t)v * W];
                for (int w = 0; w < W; ++w) cand[w] &= av[w];
            }
            if (csz > best_sz) { best_sz = csz; best.assign(cur.begin(), cur.begin() + csz); }
        }
        std::vector<uint64_t> all(W, ~0ULL);
        if (n & 63) all[W - 1] = (1ULL << (n & 63)) - 1ULL;
        expand(all.data(), 0);
    }
};

static PyObject* solve_vertex_cover(PyObject* self, PyObject* args) {
    PyObject* mat_obj;
    if (!PyArg_ParseTuple(args, "O", &mat_obj)) return nullptr;
    if (!PyList_Check(mat_obj)) Py_RETURN_NONE;
    int n = (int)PyList_GET_SIZE(mat_obj);
    if (n == 0) return PyList_New(0);

    PyObject** rows = ((PyListObject*)mat_obj)->ob_item;
    std::vector<uint8_t> in_mis(n, 0);

    if (n <= 128) {
        B128 comp[128];
        for (int i = 0; i < n; ++i) comp[i] = {0, 0};
        for (int i = 0; i < n; ++i) {
            PyObject* row = rows[i];
            if (!PyList_CheckExact(row) || PyList_GET_SIZE(row) != n) Py_RETURN_NONE;
            PyObject** cells = ((PyListObject*)row)->ob_item;
            for (int j = i + 1; j < n; ++j) {
                if (PyObject_IsTrue(cells[j]) == 0) {
                    comp[i].set(j);
                    comp[j].set(i);
                }
            }
        }
        Solver128 solver;
        solver.solve(n, comp);
        for (int i = 0; i < solver.best_sz; ++i) in_mis[solver.orig[solver.best[i]]] = 1;
    } else {
        int W = (n + 63) >> 6;
        std::vector<uint64_t> comp((size_t)n * W, 0ULL);
        for (int i = 0; i < n; ++i) {
            PyObject* row = rows[i];
            if (!PyList_CheckExact(row) || PyList_GET_SIZE(row) != n) Py_RETURN_NONE;
            PyObject** cells = ((PyListObject*)row)->ob_item;
            uint64_t* dst = &comp[(size_t)i * W];
            for (int j = i + 1; j < n; ++j) {
                if (PyObject_IsTrue(cells[j]) == 0) {
                    dst[j >> 6] |= (1ULL << (j & 63));
                    comp[(size_t)j * W + (i >> 6)] |= (1ULL << (i & 63));
                }
            }
        }
        SolverGen solver;
        solver.solve(n, comp);
        for (int i = 0; i < solver.best_sz; ++i) in_mis[solver.orig[solver.best[i]]] = 1;
    }

    int vc_sz = 0;
    for (int i = 0; i < n; ++i) if (!in_mis[i]) ++vc_sz;
    PyObject* res = PyList_New(vc_sz);
    int idx = 0;
    for (int i = 0; i < n; ++i) {
        if (!in_mis[i]) PyList_SET_ITEM(res, idx++, PyLong_FromLong(i));
    }
    return res;
}

static PyMethodDef Methods[] = {
    {"solve_vertex_cover", solve_vertex_cover, METH_VARARGS, "Exact minimum vertex cover via complement BBMC"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_vc_ext", nullptr, -1, Methods
};

PyMODINIT_FUNC PyInit__vc_ext(void) {
    return PyModule_Create(&moduledef);
}
