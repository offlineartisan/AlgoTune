#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <algorithm>

/*
 * Exact Maximum Independent Set via Bit-Parallel Tomita MCS / San Segundo BBMC
 * (Maximum Clique on the complement graph G_bar).
 * Fast uint64_t specialization for N <= 64, general multi-word bitset for N > 64.
 */

struct Solver64 {
    int n;
    uint64_t adj[64];     /* Original graph G adjacency (for coloring G_bar: same color => adjacent in G) */
    uint64_t non_adj[64]; /* Complement graph G_bar adjacency (compatible vertices for MIS) */
    int orig_id[64];
    int best_size;
    uint64_t best_mask;

    void init_from_raw(int N, const uint64_t raw_adj[64]) {
        n = N;
        /* Degeneracy / max-degree-in-G_bar ordering (Tomita MCS ordering):
         * Iteratively pick vertex with minimum degree in remaining G_bar (= max degree in G)
         * and place it at the END of the ordering. */
        int order[64];
        uint64_t rem = (N == 64) ? ~0ULL : ((1ULL << N) - 1ULL);
        for (int pos = N - 1; pos >= 0; pos--) {
            int best_v = -1;
            int max_deg_g = -1;
            uint64_t tmp = rem;
            while (tmp) {
                int v = __builtin_ctzll(tmp);
                tmp &= tmp - 1;
                int dg = __builtin_popcountll(raw_adj[v] & rem);
                if (dg > max_deg_g) {
                    max_deg_g = dg;
                    best_v = v;
                }
            }
            order[pos] = best_v;
            rem &= ~(1ULL << best_v);
        }

        uint64_t full = (N == 64) ? ~0ULL : ((1ULL << N) - 1ULL);
        for (int i = 0; i < N; i++) {
            orig_id[i] = order[i];
            uint64_t a = 0;
            uint64_t ri = raw_adj[order[i]];
            for (int j = 0; j < N; j++) {
                if ((ri >> order[j]) & 1ULL) a |= (1ULL << j);
            }
            adj[i] = a;
            non_adj[i] = (full ^ a) & ~(1ULL << i);
        }

        best_size = 0;
        best_mask = 0;

        /* Fast greedy warm-start (min-degree in G) to tighten best_size immediately */
        for (int pass = 0; pass < 3; pass++) {
            uint64_t cand = full;
            uint64_t cur = 0;
            int sz = 0;
            while (cand) {
                int chosen = -1;
                int best_score = 1000000;
                uint64_t tmp = cand;
                while (tmp) {
                    int v = __builtin_ctzll(tmp);
                    tmp &= tmp - 1;
                    int deg = __builtin_popcountll(adj[v] & cand);
                    int score = (pass == 0) ? deg : (pass == 1 ? (deg * 64 + v) : (deg * 64 + (63 - v)));
                    if (score < best_score) {
                        best_score = score;
                        chosen = v;
                    }
                }
                cur |= (1ULL << chosen);
                sz++;
                cand &= non_adj[chosen];
            }
            if (sz > best_size) {
                best_size = sz;
                best_mask = cur;
            }
        }
    }

    void expand(uint64_t P, uint64_t cur_mask, int cur_size) {
        int pop = __builtin_popcountll(P);
        if (cur_size + pop <= best_size) return;

        /* Bit-parallel sequential coloring of P in G_bar (= clique cover of P in G)
         * with Tomita MCS recoloring! */
        uint64_t color_sets[65];
        int kmin = best_size - cur_size;
        if (kmin < 0) kmin = 0;

        int order[64];
        int col[64];
        int m = 0;

        /* Partition P into color classes.
         * Vertices in classes 1..kmin are kept in color_sets[1..kmin] and need NOT be branched!
         * Only vertices that cannot fit into 1..kmin (even after recoloring) get appended to order[]! */
        int num_colors = 0;
        uint64_t uncolored = P;

        /* First fill classes 1..kmin greedily */
        for (int c = 1; c <= kmin && uncolored; c++) {
            uint64_t Q = uncolored;
            uint64_t cls = 0;
            while (Q) {
                int v = __builtin_ctzll(Q);
                cls |= (1ULL << v);
                uncolored &= ~(1ULL << v);
                Q &= adj[v]; /* Only vertices adjacent to v in G can share this color in G_bar */
            }
            color_sets[c] = cls;
            num_colors = c;
        }

        if (!uncolored) return; /* All of P fits in <= kmin colors => cannot beat best_size! */

        /* Tomita MCS recoloring: try to squeeze remaining uncolored vertices into 1..kmin! */
        if (kmin >= 2) {
            uint64_t rem = uncolored;
            while (rem) {
                int v = __builtin_ctzll(rem);
                rem &= rem - 1;
                uint64_t na_v = non_adj[v];
                /* Look for a color class k1 in [1..kmin-1] where v conflicts with EXACTLY ONE vertex w
                 * (in G_bar, conflict means edge in G_bar, i.e., w in non_adj[v]). */
                bool recolored = false;
                for (int k1 = 1; k1 < kmin; k1++) {
                    uint64_t conf = color_sets[k1] & na_v;
                    if (conf && (conf & (conf - 1)) == 0) {
                        int w = __builtin_ctzll(conf);
                        uint64_t na_w = non_adj[w];
                        for (int k2 = k1 + 1; k2 <= kmin; k2++) {
                            if ((color_sets[k2] & na_w) == 0) {
                                /* Move w from k1 to k2, put v in k1 */
                                color_sets[k1] = (color_sets[k1] ^ conf) | (1ULL << v);
                                color_sets[k2] |= conf;
                                uncolored &= ~(1ULL << v);
                                recolored = true;
                                break;
                            }
                        }
                        if (recolored) break;
                    }
                }
            }
            if (!uncolored) return;
        }

        /* Color remaining uncolored vertices into classes kmin+1, kmin+2, ... */
        int c = kmin;
        while (uncolored) {
            c++;
            uint64_t Q = uncolored;
            while (Q) {
                int v = __builtin_ctzll(Q);
                order[m] = v;
                col[m] = c;
                m++;
                uncolored &= ~(1ULL << v);
                Q &= adj[v];
            }
        }

        /* Branch on order[m-1 .. 0]; remaining_P starts as full P */
        uint64_t rem_P = P;
        for (int i = m - 1; i >= 0; i--) {
            if (cur_size + col[i] <= best_size) break;
            int v = order[i];
            uint64_t bit = 1ULL << v;
            uint64_t next_P = rem_P & non_adj[v];
            if (!next_P) {
                if (cur_size + 1 > best_size) {
                    best_size = cur_size + 1;
                    best_mask = cur_mask | bit;
                }
            } else {
                expand(next_P, cur_mask | bit, cur_size + 1);
            }
            rem_P &= ~bit;
        }
    }

    std::vector<int> solve() {
        uint64_t full = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);
        expand(full, 0ULL, 0);
        std::vector<int> res;
        res.reserve(best_size);
        uint64_t m = best_mask;
        while (m) {
            int v = __builtin_ctzll(m);
            m &= m - 1;
            res.push_back(orig_id[v]);
        }
        std::sort(res.begin(), res.end());
        return res;
    }
};

/* General multi-word BBMC solver for N > 64 */
struct SolverGeneral {
    int n, W;
    std::vector<std::vector<uint64_t>> adj, non_adj;
    std::vector<int> orig_id;
    std::vector<int> best_set, cur_set;
    int best_size;

    static inline int popcnt(const std::vector<uint64_t> &bs) {
        int s = 0;
        for (uint64_t x : bs) s += __builtin_popcountll(x);
        return s;
    }
    static inline int first_bit(const std::vector<uint64_t> &bs) {
        for (int w = 0; w < (int)bs.size(); w++) {
            if (bs[w]) return (w << 6) + __builtin_ctzll(bs[w]);
        }
        return -1;
    }

    void expand(std::vector<uint64_t> P) {
        int cur_size = (int)cur_set.size();
        int pop = popcnt(P);
        if (cur_size + pop <= best_size) return;

        int kmin = best_size - cur_size;
        if (kmin < 0) kmin = 0;

        std::vector<uint64_t> uncolored = P;
        std::vector<uint64_t> Q(W);
        for (int c = 1; c <= kmin; c++) {
            Q = uncolored;
            int v;
            while ((v = first_bit(Q)) >= 0) {
                uncolored[v >> 6] &= ~(1ULL << (v & 63));
                for (int w = 0; w < W; w++) Q[w] &= adj[v][w];
            }
            if (first_bit(uncolored) < 0) return;
        }

        std::vector<int> order, col;
        order.reserve(pop);
        col.reserve(pop);
        int c = kmin;
        while (first_bit(uncolored) >= 0) {
            c++;
            Q = uncolored;
            int v;
            while ((v = first_bit(Q)) >= 0) {
                order.push_back(v);
                col.push_back(c);
                uncolored[v >> 6] &= ~(1ULL << (v & 63));
                for (int w = 0; w < W; w++) Q[w] &= adj[v][w];
            }
        }

        std::vector<uint64_t> next_P(W);
        for (int i = (int)order.size() - 1; i >= 0; i--) {
            if (cur_size + col[i] <= best_size) break;
            int v = order[i];
            cur_set.push_back(v);
            bool empty = true;
            for (int w = 0; w < W; w++) {
                uint64_t val = P[w] & non_adj[v][w];
                next_P[w] = val;
                if (val) empty = false;
            }
            if (empty) {
                if (cur_size + 1 > best_size) {
                    best_size = cur_size + 1;
                    best_set = cur_set;
                }
            } else {
                expand(next_P);
            }
            cur_set.pop_back();
            P[v >> 6] &= ~(1ULL << (v & 63));
        }
    }

    std::vector<int> solve(int N, const std::vector<std::vector<uint64_t>> &raw_adj) {
        n = N;
        W = (N + 63) >> 6;
        /* Order by ascending degree in G */
        std::vector<int> order(N);
        std::vector<int> deg(N, 0);
        for (int i = 0; i < N; i++) {
            order[i] = i;
            deg[i] = popcnt(raw_adj[i]);
        }
        std::sort(order.begin(), order.end(), [&](int a, int b) { return deg[a] < deg[b]; });

        orig_id = order;
        adj.assign(N, std::vector<uint64_t>(W, 0));
        non_adj.assign(N, std::vector<uint64_t>(W, 0));
        for (int i = 0; i < N; i++) {
            int oi = order[i];
            for (int j = 0; j < N; j++) {
                int oj = order[j];
                if (i == j) continue;
                if ((raw_adj[oi][oj >> 6] >> (oj & 63)) & 1ULL) {
                    adj[i][j >> 6] |= (1ULL << (j & 63));
                } else {
                    non_adj[i][j >> 6] |= (1ULL << (j & 63));
                }
            }
        }
        best_size = 0;
        std::vector<uint64_t> full(W, 0);
        for (int i = 0; i < N; i++) full[i >> 6] |= (1ULL << (i & 63));
        expand(full);
        std::vector<int> res;
        res.reserve(best_size);
        for (int v : best_set) res.push_back(orig_id[v]);
        std::sort(res.begin(), res.end());
        return res;
    }
};

static PyObject *solve_mis(PyObject *self, PyObject *problem) {
    Py_ssize_t n = PyList_CheckExact(problem) ? PyList_GET_SIZE(problem) : PySequence_Size(problem);
    if (n <= 0) return PyList_New(0);

    std::vector<int> ans;
    if (n <= 64) {
        uint64_t raw_adj[64];
        memset(raw_adj, 0, sizeof(raw_adj));
        for (Py_ssize_t i = 0; i < n; i++) {
            PyObject *row = PyList_GET_ITEM(problem, i);
            uint64_t mask = 0;
            for (Py_ssize_t j = 0; j < n; j++) {
                if (i == j) continue;
                PyObject *cell = PyList_GET_ITEM(row, j);
                if (PyLong_AsLong(cell) != 0) mask |= (1ULL << j);
            }
            raw_adj[i] = mask;
        }
        /* Symmetrize just in case */
        for (Py_ssize_t i = 0; i < n; i++) {
            for (Py_ssize_t j = i + 1; j < n; j++) {
                if (((raw_adj[i] >> j) | (raw_adj[j] >> i)) & 1ULL) {
                    raw_adj[i] |= (1ULL << j);
                    raw_adj[j] |= (1ULL << i);
                }
            }
        }
        Solver64 s;
        s.init_from_raw((int)n, raw_adj);
        ans = s.solve();
    } else {
        int W = ((int)n + 63) >> 6;
        std::vector<std::vector<uint64_t>> raw_adj(n, std::vector<uint64_t>(W, 0));
        for (Py_ssize_t i = 0; i < n; i++) {
            PyObject *row = PyList_GET_ITEM(problem, i);
            for (Py_ssize_t j = i + 1; j < n; j++) {
                if (PyLong_AsLong(PyList_GET_ITEM(row, j)) != 0) {
                    raw_adj[i][j >> 6] |= (1ULL << (j & 63));
                    raw_adj[j][i >> 6] |= (1ULL << (i & 63));
                }
            }
        }
        SolverGeneral s;
        ans = s.solve((int)n, raw_adj);
    }

    PyObject *out = PyList_New((Py_ssize_t)ans.size());
    for (size_t i = 0; i < ans.size(); i++) {
        PyList_SET_ITEM(out, (Py_ssize_t)i, PyLong_FromLong(ans[i]));
    }
    return out;
}

static PyMethodDef methods[] = {
    {"solve", solve_mis, METH_O, "Exact Maximum Independent Set via bit-parallel MCS/BBMC"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_mis_ext", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__mis_ext(void) {
    return PyModule_Create(&moduledef);
}
