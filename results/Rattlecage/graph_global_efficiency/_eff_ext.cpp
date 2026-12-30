#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <immintrin.h>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cstdlib>

static PyObject *g_key_eff = NULL;

template <int WORDS>
static double run_bit_bfs(int n, const int *offsets, const int *adj,
                          const std::vector<int> &active_nodes) {
    int na = (int)active_nodes.size();
    const int BITS = WORDS * 64;

    // 64-byte aligned arrays: visited[n][WORDS], frontier[n][WORDS], next_f[n][WORDS]
    size_t stride = (size_t)WORDS;
    size_t total_words = (size_t)n * stride;
    uint64_t *visited = (uint64_t *)std::aligned_alloc(64, ((total_words * 8 + 63) & ~63ULL));
    uint64_t *frontier = (uint64_t *)std::aligned_alloc(64, ((total_words * 8 + 63) & ~63ULL));
    uint64_t *next_f = (uint64_t *)std::aligned_alloc(64, ((total_words * 8 + 63) & ~63ULL));

    double total_inv = 0.0;

    for (int start = 0; start < na; start += BITS) {
        int end = std::min(start + BITS, na);
        int cnt = end - start;

        std::memset(visited, 0, total_words * sizeof(uint64_t));
        std::memset(frontier, 0, total_words * sizeof(uint64_t));
        std::memset(next_f, 0, total_words * sizeof(uint64_t));

        // Distance 0: mark sources in visited; Distance 1: directly populate frontier from neighbors!
        uint64_t d1_count = 0;
        for (int b = 0; b < cnt; ++b) {
            int s = active_nodes[start + b];
            int w = b >> 6;
            uint64_t bit = 1ULL << (b & 63);
            visited[(size_t)s * stride + w] |= bit;
            int e0 = offsets[s], e1 = offsets[s + 1];
            d1_count += (uint64_t)(e1 - e0);
            for (int e = e0; e < e1; ++e) {
                int v = adj[e];
                visited[(size_t)v * stride + w] |= bit;
                frontier[(size_t)v * stride + w] |= bit;
            }
        }
        total_inv += (double)d1_count;

        for (int dist = 2; ; ++dist) {
            // Propagate frontier -> next_f
            if constexpr (WORDS == 1) {
                for (int u = 0; u < n; ++u) {
                    uint64_t f = frontier[u];
                    if (!f) continue;
                    int e0 = offsets[u], e1 = offsets[u + 1];
                    for (int e = e0; e < e1; ++e) {
                        next_f[adj[e]] |= f;
                    }
                }
                uint64_t newly_cnt = 0;
                for (int v = 0; v < n; ++v) {
                    uint64_t nf = next_f[v];
                    next_f[v] = 0;
                    uint64_t vis = visited[v];
                    uint64_t nw = nf & ~vis;
                    visited[v] = vis | nw;
                    frontier[v] = nw;
                    if (nw) newly_cnt += (uint64_t)__builtin_popcountll(nw);
                }
                if (newly_cnt == 0) break;
                total_inv += (double)newly_cnt / (double)dist;
            } else if constexpr (WORDS == 8) {
#ifdef __AVX512F__
                __m512i zero = _mm512_setzero_si512();
                for (int u = 0; u < n; ++u) {
                    __m512i fu = _mm512_load_si512((const void *)(frontier + (size_t)u * 8));
                    if (_mm512_test_epi64_mask(fu, fu) == 0) continue;
                    int e0 = offsets[u], e1 = offsets[u + 1];
                    for (int e = e0; e < e1; ++e) {
                        uint64_t *dst = next_f + (size_t)adj[e] * 8;
                        __m512i cur = _mm512_load_si512((const void *)dst);
                        _mm512_store_si512((void *)dst, _mm512_or_si512(cur, fu));
                    }
                }
                __m512i acc_pop = _mm512_setzero_si512();
                for (int v = 0; v < n; ++v) {
                    uint64_t *np = next_f + (size_t)v * 8;
                    uint64_t *vp = visited + (size_t)v * 8;
                    uint64_t *fp = frontier + (size_t)v * 8;
                    __m512i nf = _mm512_load_si512((const void *)np);
                    _mm512_store_si512((void *)np, zero);
                    __m512i vis = _mm512_load_si512((const void *)vp);
                    __m512i nw = _mm512_andnot_si512(vis, nf);
                    _mm512_store_si512((void *)vp, _mm512_or_si512(vis, nw));
                    _mm512_store_si512((void *)fp, nw);
#ifdef __AVX512VPOPCNTDQ__
                    acc_pop = _mm512_add_epi64(acc_pop, _mm512_popcnt_epi64(nw));
#else
                    alignas(64) uint64_t tmp[8];
                    _mm512_store_si512((void *)tmp, nw);
                    uint64_t c = 0;
                    for (int w = 0; w < 8; ++w) c += (uint64_t)__builtin_popcountll(tmp[w]);
                    acc_pop = _mm512_add_epi64(acc_pop, _mm512_set_epi64(0,0,0,0,0,0,0,c));
#endif
                }
                alignas(64) uint64_t pops[8];
                _mm512_store_si512((void *)pops, acc_pop);
                uint64_t newly_cnt = pops[0] + pops[1] + pops[2] + pops[3] +
                                     pops[4] + pops[5] + pops[6] + pops[7];
                if (newly_cnt == 0) break;
                total_inv += (double)newly_cnt / (double)dist;
#else
                for (int u = 0; u < n; ++u) {
                    const uint64_t *fu = frontier + (size_t)u * WORDS;
                    uint64_t any = 0;
                    for (int w = 0; w < WORDS; ++w) any |= fu[w];
                    if (!any) continue;
                    int e0 = offsets[u], e1 = offsets[u + 1];
                    for (int e = e0; e < e1; ++e) {
                        uint64_t *dst = next_f + (size_t)adj[e] * WORDS;
                        for (int w = 0; w < WORDS; ++w) dst[w] |= fu[w];
                    }
                }
                uint64_t newly_cnt = 0;
                for (int v = 0; v < n; ++v) {
                    uint64_t *np = next_f + (size_t)v * WORDS;
                    uint64_t *vp = visited + (size_t)v * WORDS;
                    uint64_t *fp = frontier + (size_t)v * WORDS;
                    for (int w = 0; w < WORDS; ++w) {
                        uint64_t nw = np[w] & ~vp[w];
                        np[w] = 0;
                        vp[w] |= nw;
                        fp[w] = nw;
                        if (nw) newly_cnt += (uint64_t)__builtin_popcountll(nw);
                    }
                }
                if (newly_cnt == 0) break;
                total_inv += (double)newly_cnt / (double)dist;
#endif
            }
        }
    }

    std::free(visited);
    std::free(frontier);
    std::free(next_f);
    return total_inv;
}

static PyObject *global_efficiency(PyObject *self, PyObject *adj_obj) {
    if (!PyList_Check(adj_obj)) {
        PyErr_SetString(PyExc_TypeError, "adjacency_list must be a list");
        return NULL;
    }
    Py_ssize_t n_py = PyList_GET_SIZE(adj_obj);
    int n = (int)n_py;
    if (n <= 1) {
        PyObject *res = _PyDict_NewPresized(1);
        PyObject *val = PyFloat_FromDouble(0.0);
        PyDict_SetItem(res, g_key_eff, val);
        Py_DECREF(val);
        return res;
    }

    // Parse undirected edges exactly matching reference: for u, neighbors: for v in neighbors: if u < v: add_edge(u, v)
    std::vector<int> deg(n, 0);
    std::vector<std::pair<int, int>> edges;
    edges.reserve((size_t)n * 5);

    bool maybe_dup = false;
    for (int u = 0; u < n; ++u) {
        PyObject *row = PyList_GET_ITEM(adj_obj, u);
        if (!PyList_Check(row)) {
            PyErr_SetString(PyExc_TypeError, "adjacency_list entries must be lists");
            return NULL;
        }
        Py_ssize_t len = PyList_GET_SIZE(row);
        int prev = -1;
        for (Py_ssize_t j = 0; j < len; ++j) {
            long v_long = PyLong_AsLong(PyList_GET_ITEM(row, j));
            int v = (int)v_long;
            if (v > u && v < n) {
                if (v <= prev) maybe_dup = true;
                prev = v;
                edges.push_back({u, v});
                deg[u]++;
                deg[v]++;
            }
        }
    }

    if (maybe_dup && !edges.empty()) {
        std::sort(edges.begin(), edges.end());
        edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
        std::fill(deg.begin(), deg.end(), 0);
        for (const auto &e : edges) {
            deg[e.first]++;
            deg[e.second]++;
        }
    }

    std::vector<int> offsets(n + 1, 0);
    std::vector<int> active_nodes;
    active_nodes.reserve(n);
    for (int i = 0; i < n; ++i) {
        offsets[i + 1] = offsets[i] + deg[i];
        if (deg[i] > 0) active_nodes.push_back(i);
    }

    double eff = 0.0;
    if (!active_nodes.empty()) {
        std::vector<int> adj(offsets[n]);
        std::vector<int> cur = offsets;
        for (const auto &e : edges) {
            adj[cur[e.first]++] = e.second;
            adj[cur[e.second]++] = e.first;
        }

        double total_inv;
        if (active_nodes.size() <= 64) {
            total_inv = run_bit_bfs<1>(n, offsets.data(), adj.data(), active_nodes);
        } else {
            total_inv = run_bit_bfs<8>(n, offsets.data(), adj.data(), active_nodes);
        }
        eff = total_inv / ((double)n * (double)(n - 1));
    }

    PyObject *res = _PyDict_NewPresized(1);
    PyObject *val = PyFloat_FromDouble(eff);
    PyDict_SetItem(res, g_key_eff, val);
    Py_DECREF(val);
    return res;
}

static PyMethodDef EffMethods[] = {
    {"global_efficiency", global_efficiency, METH_O, "Fast AVX-512 bit-parallel BFS global efficiency."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef effmodule = {
    PyModuleDef_HEAD_INIT,
    "_eff_ext",
    NULL,
    -1,
    EffMethods
};

PyMODINIT_FUNC PyInit__eff_ext(void) {
    PyObject *m = PyModule_Create(&effmodule);
    if (!m) return NULL;
    g_key_eff = PyUnicode_InternFromString("global_efficiency");
    return m;
}
