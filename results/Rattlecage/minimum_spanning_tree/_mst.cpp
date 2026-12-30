#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace {

struct Edge {
    double w;
    int u, v;
    int idx;
};

struct DSU {
    std::vector<int> parent;
    std::vector<uint8_t> rank_;
    explicit DSU(int n) : parent(n), rank_(n, 0) {
        for (int i = 0; i < n; ++i) parent[i] = i;
    }
    int find(int x) {
        int r = x;
        while (parent[r] != r) r = parent[r];
        while (parent[x] != r) {
            int p = parent[x];
            parent[x] = r;
            x = p;
        }
        return r;
    }
    bool unite(int a, int b) {
        a = find(a);
        b = find(b);
        if (a == b) return false;
        if (rank_[a] < rank_[b]) std::swap(a, b);
        parent[b] = a;
        if (rank_[a] == rank_[b]) ++rank_[a];
        return true;
    }
};

static inline bool read_edge_fast(PyObject* item, int& u, int& v, double& w) {
    if (PyList_CheckExact(item)) {
        PyObject** it = ((PyListObject*)item)->ob_item;
        u = (int)PyLong_AsLong(it[0]);
        v = (int)PyLong_AsLong(it[1]);
        w = PyFloat_CheckExact(it[2]) ? PyFloat_AS_DOUBLE(it[2]) : PyFloat_AsDouble(it[2]);
        return true;
    }
    if (PyTuple_CheckExact(item)) {
        u = (int)PyLong_AsLong(PyTuple_GET_ITEM(item, 0));
        v = (int)PyLong_AsLong(PyTuple_GET_ITEM(item, 1));
        PyObject* wo = PyTuple_GET_ITEM(item, 2);
        w = PyFloat_CheckExact(wo) ? PyFloat_AS_DOUBLE(wo) : PyFloat_AsDouble(wo);
        return true;
    }
    PyObject* f = PySequence_Fast(item, "edge must be sequence");
    if (!f) return false;
    PyObject** it = PySequence_Fast_ITEMS(f);
    u = (int)PyLong_AsLong(it[0]);
    v = (int)PyLong_AsLong(it[1]);
    w = PyFloat_AsDouble(it[2]);
    Py_DECREF(f);
    return true;
}

static PyObject* py_solve_mst(PyObject* self, PyObject* arg) {
    if (!PyDict_Check(arg)) {
        PyErr_SetString(PyExc_TypeError, "problem must be a dict");
        return nullptr;
    }
    int n = (int)PyLong_AsLong(PyDict_GetItemString(arg, "num_nodes"));
    PyObject* edges_obj = PyDict_GetItemString(arg, "edges");
    PyObject* edges_seq = PySequence_Fast(edges_obj, "edges must be sequence");
    if (!edges_seq) return nullptr;

    Py_ssize_t m = PySequence_Fast_GET_SIZE(edges_seq);
    PyObject** items = PySequence_Fast_ITEMS(edges_seq);

    if (n <= 1 || m == 0) {
        Py_DECREF(edges_seq);
        PyObject* out = PyDict_New();
        PyObject* lst = PyList_New(0);
        PyDict_SetItemString(out, "mst_edges", lst);
        Py_DECREF(lst);
        return out;
    }

    // Sample first min(m, 256) edges to choose a filter threshold
    double w_min = std::numeric_limits<double>::infinity();
    double w_max = -std::numeric_limits<double>::infinity();
    Py_ssize_t sample_n = std::min<Py_ssize_t>(m, 256);
    for (Py_ssize_t i = 0; i < sample_n; ++i) {
        int u, v; double w;
        if (!read_edge_fast(items[i], u, v, w)) { Py_DECREF(edges_seq); return nullptr; }
        if (w < w_min) w_min = w;
        if (w > w_max) w_max = w;
    }
    double thr = w_max + 1.0;
    bool use_filter = (m > (Py_ssize_t)n * 8 && w_max > w_min);
    if (use_filter) {
        double frac = std::min(1.0, (8.0 * (double)n) / (double)m);
        thr = w_min + (w_max - w_min) * frac;
    }

    // Single pass: verify canonical (u < v, strictly increasing (u, v)) order AND collect filtered edges
    std::vector<Edge> small_edges;
    small_edges.reserve(use_filter ? (size_t)std::min<Py_ssize_t>(m, (Py_ssize_t)n * 12) : (size_t)m);
    bool canonical = true;
    int prev_u = -1, prev_v = -1;

    for (Py_ssize_t i = 0; i < m; ++i) {
        int u, v; double w;
        if (!read_edge_fast(items[i], u, v, w)) { Py_DECREF(edges_seq); return nullptr; }
        if (canonical) {
            if (!(0 <= u && u < v && v < n) || (u < prev_u) || (u == prev_u && v <= prev_v)) {
                canonical = false;
            } else {
                prev_u = u;
                prev_v = v;
            }
        }
        if (w <= thr && !std::isnan(w)) {
            small_edges.push_back({w, u, v, (int)i});
        }
    }

    std::vector<Edge> mst;
    mst.reserve(n - 1);

    if (canonical) {
        // Exact NetworkX order == input index i!
        auto cmp = [](const Edge& a, const Edge& b) {
            if (a.w != b.w) return a.w < b.w;
            return a.idx < b.idx;
        };
        std::sort(small_edges.begin(), small_edges.end(), cmp);
        DSU dsu(n);
        for (const auto& e : small_edges) {
            if (dsu.unite(e.u, e.v)) {
                mst.push_back(e);
                if ((int)mst.size() == n - 1) break;
            }
        }
        if ((int)mst.size() < n - 1 && use_filter) {
            // Collect remaining edges > thr
            std::vector<Edge> rest;
            for (Py_ssize_t i = 0; i < m; ++i) {
                int u, v; double w;
                read_edge_fast(items[i], u, v, w);
                if (w > thr && !std::isnan(w)) {
                    rest.push_back({w, u, v, (int)i});
                }
            }
            std::sort(rest.begin(), rest.end(), cmp);
            for (const auto& e : rest) {
                if (dsu.unite(e.u, e.v)) {
                    mst.push_back(e);
                    if ((int)mst.size() == n - 1) break;
                }
            }
        }
    } else {
        // Replicate exact NetworkX Graph insertion & G.edges() iteration order
        std::vector<std::vector<std::pair<int, double>>> adj(n);
        std::vector<std::unordered_map<int, size_t>> pos_map(n);
        for (Py_ssize_t i = 0; i < m; ++i) {
            int u, v; double w;
            read_edge_fast(items[i], u, v, w);
            if (u < 0 || u >= n || v < 0 || v >= n) continue;
            auto it1 = pos_map[u].find(v);
            if (it1 == pos_map[u].end()) {
                pos_map[u][v] = adj[u].size();
                adj[u].push_back({v, w});
            } else {
                adj[u][it1->second].second = w;
            }
            if (u != v) {
                auto it2 = pos_map[v].find(u);
                if (it2 == pos_map[v].end()) {
                    pos_map[v][u] = adj[v].size();
                    adj[v].push_back({u, w});
                } else {
                    adj[v][it2->second].second = w;
                }
            }
        }
        std::vector<Edge> all_e;
        all_e.reserve((size_t)m);
        int idx = 0;
        for (int u = 0; u < n; ++u) {
            for (const auto& [v, w] : adj[u]) {
                if (v >= u && !std::isnan(w)) {
                    all_e.push_back({w, u, v, idx++});
                }
            }
        }
        std::sort(all_e.begin(), all_e.end(), [](const Edge& a, const Edge& b) {
            if (a.w != b.w) return a.w < b.w;
            return a.idx < b.idx;
        });
        DSU dsu(n);
        for (const auto& e : all_e) {
            if (dsu.unite(e.u, e.v)) {
                int a = e.u, b = e.v;
                if (a > b) std::swap(a, b);
                mst.push_back({e.w, a, b, 0});
                if ((int)mst.size() == n - 1) break;
            }
        }
    }

    Py_DECREF(edges_seq);

    // Sort MST edges by (u, v)
    std::sort(mst.begin(), mst.end(), [](const Edge& a, const Edge& b) {
        if (a.u != b.u) return a.u < b.u;
        return a.v < b.v;
    });

    PyObject* res_list = PyList_New((Py_ssize_t)mst.size());
    for (size_t i = 0; i < mst.size(); ++i) {
        PyObject* e = PyList_New(3);
        PyList_SET_ITEM(e, 0, PyLong_FromLong(mst[i].u));
        PyList_SET_ITEM(e, 1, PyLong_FromLong(mst[i].v));
        PyList_SET_ITEM(e, 2, PyFloat_FromDouble(mst[i].w));
        PyList_SET_ITEM(res_list, (Py_ssize_t)i, e);
    }
    PyObject* out = PyDict_New();
    PyDict_SetItemString(out, "mst_edges", res_list);
    Py_DECREF(res_list);
    return out;
}

static PyMethodDef Methods[] = {
    {"solve_mst", py_solve_mst, METH_O, "Fast Filter-Kruskal MST matching NetworkX"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef mod = {
    PyModuleDef_HEAD_INIT, "_mst", nullptr, -1, Methods
};

} // namespace

PyMODINIT_FUNC PyInit__mst(void) {
    return PyModule_Create(&mod);
}
