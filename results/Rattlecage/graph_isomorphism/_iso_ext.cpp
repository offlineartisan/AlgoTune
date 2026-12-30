#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct GraphData {
    int n;
    int W;
    std::vector<int> head;
    std::vector<int> to;
    std::vector<int> deg;
    std::vector<uint64_t> bits;

    inline bool has_edge(int u, int v) const {
        return (bits[(size_t)u * W + (v >> 6)] >> (v & 63)) & 1ULL;
    }
};

static bool parse_graph(PyObject* edges_obj, int n, GraphData& g) {
    g.n = n;
    g.W = (n + 63) >> 6;
    g.deg.assign(n, 0);
    g.bits.assign((size_t)n * g.W, 0ULL);

    if (!PyList_Check(edges_obj)) return false;
    Py_ssize_t m = PyList_GET_SIZE(edges_obj);
    PyObject** items = ((PyListObject*)edges_obj)->ob_item;

    std::vector<std::pair<int, int>> edges;
    edges.reserve(m);

    for (Py_ssize_t i = 0; i < m; ++i) {
        PyObject* e = items[i];
        PyObject *ou, *ov;
        if (PyList_CheckExact(e)) {
            if (PyList_GET_SIZE(e) != 2) return false;
            ou = PyList_GET_ITEM(e, 0);
            ov = PyList_GET_ITEM(e, 1);
        } else if (PyTuple_CheckExact(e)) {
            if (PyTuple_GET_SIZE(e) != 2) return false;
            ou = PyTuple_GET_ITEM(e, 0);
            ov = PyTuple_GET_ITEM(e, 1);
        } else {
            return false;
        }
        long u = PyLong_AsLong(ou);
        long v = PyLong_AsLong(ov);
        if ((unsigned long)u >= (unsigned long)n || (unsigned long)v >= (unsigned long)n) {
            PyErr_Clear();
            return false;
        }
        if (u == v) continue;
        uint64_t mask_v = 1ULL << (v & 63);
        uint64_t& cell = g.bits[(size_t)u * g.W + (v >> 6)];
        if (!(cell & mask_v)) {
            cell |= mask_v;
            g.bits[(size_t)v * g.W + (u >> 6)] |= (1ULL << (u & 63));
            g.deg[u]++;
            g.deg[v]++;
            edges.emplace_back((int)u, (int)v);
        }
    }

    g.head.assign(n + 1, 0);
    for (int i = 0; i < n; ++i) g.head[i + 1] = g.head[i] + g.deg[i];
    g.to.resize(g.head[n]);
    std::vector<int> cur = g.head;
    for (auto& e : edges) {
        g.to[cur[e.first]++] = e.second;
        g.to[cur[e.second]++] = e.first;
    }
    return true;
}

struct Key {
    int old_c;
    uint64_t h1;
    uint64_t h2;
    int v;
    bool operator<(const Key& o) const {
        if (old_c != o.old_c) return old_c < o.old_c;
        if (h1 != o.h1) return h1 < o.h1;
        return h2 < o.h2;
    }
    bool same_sig(const Key& o) const {
        return old_c == o.old_c && h1 == o.h1 && h2 == o.h2;
    }
};

// Refine coloring for both graphs simultaneously.
// Returns number of color classes, or -1 if partitions mismatch.
static int refine_wl(const GraphData& g1, const GraphData& g2,
                     std::vector<int>& c1, std::vector<int>& c2,
                     std::vector<Key>& k1, std::vector<Key>& k2,
                     int cur_classes) {
    const int n = g1.n;
    while (cur_classes < n) {
        for (int u = 0; u < n; ++u) {
            uint64_t s1 = 0, s2 = 0;
            int st = g1.head[u], en = g1.head[u + 1];
            for (int e = st; e < en; ++e) {
                uint64_t col = (uint64_t)c1[g1.to[e]];
                uint64_t z = splitmix64(col + 1ULL);
                s1 += z;
                s2 ^= splitmix64(z ^ 0x517cc1b727220a95ULL);
            }
            k1[u] = {c1[u], s1, s2, u};
        }
        for (int u = 0; u < n; ++u) {
            uint64_t s1 = 0, s2 = 0;
            int st = g2.head[u], en = g2.head[u + 1];
            for (int e = st; e < en; ++e) {
                uint64_t col = (uint64_t)c2[g2.to[e]];
                uint64_t z = splitmix64(col + 1ULL);
                s1 += z;
                s2 ^= splitmix64(z ^ 0x517cc1b727220a95ULL);
            }
            k2[u] = {c2[u], s1, s2, u};
        }
        std::sort(k1.begin(), k1.end());
        std::sort(k2.begin(), k2.end());

        int new_classes = 0;
        for (int i = 0; i < n; ++i) {
            if (!k1[i].same_sig(k2[i])) return -1;
            if (i > 0 && !k1[i].same_sig(k1[i - 1])) {
                ++new_classes;
            }
            c1[k1[i].v] = new_classes;
            c2[k2[i].v] = new_classes;
        }
        ++new_classes;
        if (new_classes == cur_classes) break;
        cur_classes = new_classes;
    }
    return cur_classes;
}

static bool verify_mapping(const GraphData& g1, const GraphData& g2, const std::vector<int>& mapping) {
    const int n = g1.n;
    for (int u = 0; u < n; ++u) {
        int mu = mapping[u];
        int st = g1.head[u], en = g1.head[u + 1];
        for (int e = st; e < en; ++e) {
            int v = g1.to[e];
            if (v > u && !g2.has_edge(mu, mapping[v])) return false;
        }
    }
    return true;
}

static bool search_iso(const GraphData& g1, const GraphData& g2,
                       std::vector<int> c1, std::vector<int> c2,
                       int num_classes,
                       std::vector<Key>& k1, std::vector<Key>& k2,
                       std::vector<int>& out_map) {
    const int n = g1.n;
    if (num_classes == n) {
        std::vector<int> inv2(n);
        for (int v = 0; v < n; ++v) inv2[c2[v]] = v;
        for (int u = 0; u < n; ++u) out_map[u] = inv2[c1[u]];
        return verify_mapping(g1, g2, out_map);
    }

    // Find smallest non-singleton color class
    std::vector<int> cnt(num_classes, 0);
    for (int u = 0; u < n; ++u) cnt[c1[u]]++;
    int best_col = -1, best_sz = n + 1;
    for (int c = 0; c < num_classes; ++c) {
        if (cnt[c] > 1 && cnt[c] < best_sz) {
            best_sz = cnt[c];
            best_col = c;
            if (best_sz == 2) break;
        }
    }
    if (best_col < 0) return false;

    int u_pick = -1;
    for (int u = 0; u < n; ++u) {
        if (c1[u] == best_col) { u_pick = u; break; }
    }

    std::vector<int> cand_v;
    cand_v.reserve(best_sz);
    for (int v = 0; v < n; ++v) {
        if (c2[v] == best_col) cand_v.push_back(v);
    }

    for (int v_pick : cand_v) {
        std::vector<int> nc1 = c1;
        std::vector<int> nc2 = c2;
        nc1[u_pick] = num_classes;
        nc2[v_pick] = num_classes;
        int next_classes = refine_wl(g1, g2, nc1, nc2, k1, k2, num_classes + 1);
        if (next_classes < 0) continue;
        if (search_iso(g1, g2, std::move(nc1), std::move(nc2), next_classes, k1, k2, out_map)) {
            return true;
        }
    }
    return false;
}

static PyObject* find_isomorphism(PyObject* self, PyObject* args) {
    int n;
    PyObject *e1_obj, *e2_obj;
    if (!PyArg_ParseTuple(args, "iOO", &n, &e1_obj, &e2_obj)) return nullptr;

    if (n <= 0) return PyList_New(0);
    if (n == 1) {
        PyObject* res = PyList_New(1);
        PyList_SET_ITEM(res, 0, PyLong_FromLong(0));
        return res;
    }

    GraphData g1, g2;
    if (!parse_graph(e1_obj, n, g1) || !parse_graph(e2_obj, n, g2)) {
        Py_RETURN_NONE;
    }
    if (g1.to.size() != g2.to.size()) {
        PyObject* res = PyList_New(n);
        for (int i = 0; i < n; ++i) PyList_SET_ITEM(res, i, PyLong_FromLong(-1));
        return res;
    }

    // Initial degree coloring
    std::vector<int> c1(n), c2(n);
    std::vector<Key> k1(n), k2(n);
    for (int i = 0; i < n; ++i) {
        k1[i] = {g1.deg[i], 0, 0, i};
        k2[i] = {g2.deg[i], 0, 0, i};
    }
    std::sort(k1.begin(), k1.end());
    std::sort(k2.begin(), k2.end());

    int num_classes = 0;
    for (int i = 0; i < n; ++i) {
        if (k1[i].old_c != k2[i].old_c) {
            PyObject* res = PyList_New(n);
            for (int j = 0; j < n; ++j) PyList_SET_ITEM(res, j, PyLong_FromLong(-1));
            return res;
        }
        if (i > 0 && k1[i].old_c != k1[i - 1].old_c) ++num_classes;
        c1[k1[i].v] = num_classes;
        c2[k2[i].v] = num_classes;
    }
    ++num_classes;

    num_classes = refine_wl(g1, g2, c1, c2, k1, k2, num_classes);
    std::vector<int> mapping(n, -1);
    bool ok = false;
    if (num_classes > 0) {
        ok = search_iso(g1, g2, std::move(c1), std::move(c2), num_classes, k1, k2, mapping);
    }

    PyObject* res = PyList_New(n);
    if (ok) {
        for (int i = 0; i < n; ++i) PyList_SET_ITEM(res, i, PyLong_FromLong(mapping[i]));
    } else {
        for (int i = 0; i < n; ++i) PyList_SET_ITEM(res, i, PyLong_FromLong(-1));
    }
    return res;
}

static PyMethodDef Methods[] = {
    {"find_isomorphism", find_isomorphism, METH_VARARGS, "Fast WL + individualization-refinement isomorphism"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_iso_ext", nullptr, -1, Methods
};

PyMODINIT_FUNC PyInit__iso_ext(void) {
    return PyModule_Create(&moduledef);
}
