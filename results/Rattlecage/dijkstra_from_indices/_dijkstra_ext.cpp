#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <immintrin.h>
#include <cstdint>
#include <cmath>
#include <limits>
#include <vector>
#include <cstring>

static inline int32_t fast_pylong_int32(PyObject* o) {
    if (PyLong_CheckExact(o)) {
        PyLongObject* lo = (PyLongObject*)o;
        Py_ssize_t sz = Py_SIZE(lo);
        if (sz == 1) return (int32_t)lo->ob_digit[0];
        if (sz == 0) return 0;
    }
    return (int32_t)PyLong_AsLong(o);
}

struct HeapNode {
    double dist;
    int32_t node;
};

// Reused scratch buffers across calls (zero malloc/page-fault overhead!)
static std::vector<int32_t> g_indptr;
static std::vector<int32_t> g_indices;
static std::vector<int32_t> g_weights_i;
static std::vector<double>  g_weights_d;
static std::vector<int32_t> g_dist_i;
static std::vector<int32_t> g_buckets[1024];

static PyObject* solve_dijkstra(PyObject* self, PyObject* args) {
    PyObject *data_obj, *indices_obj, *indptr_obj, *sources_obj;
    int n;
    if (!PyArg_ParseTuple(args, "OOOiO", &data_obj, &indices_obj, &indptr_obj, &n, &sources_obj)) {
        return nullptr;
    }

    PyObject* data_seq = PySequence_Fast(data_obj, "data");
    PyObject* idx_seq  = PySequence_Fast(indices_obj, "indices");
    PyObject* ptr_seq  = PySequence_Fast(indptr_obj, "indptr");
    PyObject* src_seq  = PySequence_Fast(sources_obj, "sources");
    if (!data_seq || !idx_seq || !ptr_seq || !src_seq) {
        Py_XDECREF(data_seq); Py_XDECREF(idx_seq); Py_XDECREF(ptr_seq); Py_XDECREF(src_seq);
        return nullptr;
    }

    Py_ssize_t nnz = PySequence_Fast_GET_SIZE(data_seq);
    Py_ssize_t nsrc = PySequence_Fast_GET_SIZE(src_seq);
    if (nsrc == 0 || n <= 0) {
        Py_DECREF(data_seq); Py_DECREF(idx_seq); Py_DECREF(ptr_seq); Py_DECREF(src_seq);
        Py_RETURN_NONE;
    }

    PyObject** ptr_it  = PySequence_Fast_ITEMS(ptr_seq);
    PyObject** idx_it  = PySequence_Fast_ITEMS(idx_seq);
    PyObject** data_it = PySequence_Fast_ITEMS(data_seq);
    PyObject** src_it  = PySequence_Fast_ITEMS(src_seq);

    if ((int)g_indptr.size() < n + 1) g_indptr.resize(n + 1);
    int32_t* indptr = g_indptr.data();
    for (int i = 0; i <= n; ++i) indptr[i] = fast_pylong_int32(ptr_it[i]);

    std::vector<int32_t> sources(nsrc);
    for (Py_ssize_t i = 0; i < nsrc; ++i) sources[i] = fast_pylong_int32(src_it[i]);

    if ((Py_ssize_t)g_indices.size() < nnz) g_indices.resize(nnz);
    int32_t* indices = g_indices.data();

    bool all_small_int = true;
    bool first_is_int = (nnz > 0 && PyLong_CheckExact(data_it[0]));
    uint64_t h_diff = 0;

    if (first_is_int) {
        if ((Py_ssize_t)g_weights_i.size() < nnz) g_weights_i.resize(nnz);
        int32_t* wi = g_weights_i.data();
        for (int u = 0; u < n; ++u) {
            int32_t p0 = indptr[u], p1 = indptr[u + 1];
            uint64_t uh1 = (uint64_t)(uint32_t)u * 0x9e3779b97f4a7c15ULL;
            uint64_t uh2 = (uint64_t)(uint32_t)u * 0xbf58476d1ce4e5b9ULL;
            for (int32_t k = p0; k < p1; ++k) {
                if (k + 16 < p1) {
                    _mm_prefetch((const char*)idx_it[k + 16], _MM_HINT_T0);
                    _mm_prefetch((const char*)data_it[k + 16], _MM_HINT_T0);
                }
                int32_t v = fast_pylong_int32(idx_it[k]);
                indices[k] = v;
                PyObject* dw = data_it[k];
                if (__builtin_expect(PyLong_CheckExact(dw), 1)) {
                    PyLongObject* lo = (PyLongObject*)dw;
                    Py_ssize_t sz = Py_SIZE(lo);
                    int32_t w;
                    if (__builtin_expect(sz == 1, 1)) w = (int32_t)lo->ob_digit[0];
                    else if (sz == 0) w = 0;
                    else w = (int32_t)PyLong_AsLong(dw);
                    wi[k] = w;
                    if (__builtin_expect(w < 0 || w > 512, 0)) all_small_int = false;
                    uint64_t a = uh1 ^ ((uint64_t)(uint32_t)v * 0xbf58476d1ce4e5b9ULL);
                    uint64_t b = ((uint64_t)(uint32_t)v * 0x9e3779b97f4a7c15ULL) ^ uh2;
                    h_diff += (a - b) * (uint64_t)((uint32_t)w + 1u);
                } else {
                    all_small_int = false;
                    if ((Py_ssize_t)g_weights_d.size() < nnz) g_weights_d.resize(nnz);
                    double* wd = g_weights_d.data();
                    for (int32_t j = 0; j < k; ++j) wd[j] = (double)wi[j];
                    h_diff = 1;
                    for (int32_t j = k; j < nnz; ++j) {
                        indices[j] = fast_pylong_int32(idx_it[j]);
                        PyObject* dj = data_it[j];
                        wd[j] = PyFloat_CheckExact(dj) ? PyFloat_AS_DOUBLE(dj) : PyFloat_AsDouble(dj);
                    }
                    goto done_parse;
                }
            }
        }
    } else {
        all_small_int = false;
        if ((Py_ssize_t)g_weights_d.size() < nnz) g_weights_d.resize(nnz);
        double* wd = g_weights_d.data();
        for (int u = 0; u < n; ++u) {
            int32_t p0 = indptr[u], p1 = indptr[u + 1];
            uint64_t uh1 = (uint64_t)(uint32_t)u * 0x9e3779b97f4a7c15ULL;
            uint64_t uh2 = (uint64_t)(uint32_t)u * 0xbf58476d1ce4e5b9ULL;
            for (int32_t k = p0; k < p1; ++k) {
                int32_t v = fast_pylong_int32(idx_it[k]);
                indices[k] = v;
                PyObject* dw = data_it[k];
                double w = PyFloat_CheckExact(dw) ? PyFloat_AS_DOUBLE(dw) : PyFloat_AsDouble(dw);
                wd[k] = w;
                uint64_t wb;
                std::memcpy(&wb, &w, sizeof(wb));
                uint64_t a = uh1 ^ ((uint64_t)(uint32_t)v * 0xbf58476d1ce4e5b9ULL);
                uint64_t b = ((uint64_t)(uint32_t)v * 0x9e3779b97f4a7c15ULL) ^ uh2;
                h_diff += (a - b) * (wb | 1ULL);
            }
        }
    }

done_parse:
    Py_DECREF(data_seq); Py_DECREF(idx_seq); Py_DECREF(ptr_seq); Py_DECREF(src_seq);
    if (PyErr_Occurred()) return nullptr;

    bool is_symmetric = (h_diff == 0);

    // FAST PATH: Symmetric graph with small positive integer weights (<= 512) -> Reused Dial's circular buckets!
    if (is_symmetric && all_small_int && first_is_int) {
        constexpr int32_t INF_I = 0x3FFFFFFF;
        if ((int)g_dist_i.size() < n) g_dist_i.resize(n);
        int32_t* __restrict dist = g_dist_i.data();
        for (int i = 0; i < n; ++i) dist[i] = INF_I;

        constexpr int B = 1024;
        constexpr int BMASK = B - 1;
        // Buckets are empty after previous run!
        int32_t active_cnt = 0;
        for (int32_t s : sources) {
            if (s >= 0 && s < n && dist[s] != 0) {
                dist[s] = 0;
                g_buckets[0].push_back(s);
                ++active_cnt;
            }
        }

        const int32_t* __restrict ptr = indptr;
        const int32_t* __restrict idx = indices;
        const int32_t* __restrict wi  = g_weights_i.data();

        int32_t cur_d = 0;
        while (active_cnt > 0) {
            while (g_buckets[cur_d & BMASK].empty()) ++cur_d;
            auto& cur_bk = g_buckets[cur_d & BMASK];
            while (!cur_bk.empty()) {
                int32_t u = cur_bk.back();
                cur_bk.pop_back();
                --active_cnt;
                if (dist[u] != cur_d) continue;

                int32_t p0 = ptr[u], p1 = ptr[u + 1];
                for (int32_t k = p0; k < p1; ++k) {
                    int32_t v = idx[k];
                    int32_t nd = cur_d + wi[k];
                    if (nd < dist[v]) {
                        dist[v] = nd;
                        g_buckets[nd & BMASK].push_back(v);
                        ++active_cnt;
                    }
                }
            }
            ++cur_d;
        }

        PyObject* row = PyList_New(n);
        for (int i = 0; i < n; ++i) {
            if (dist[i] >= INF_I) {
                Py_INCREF(Py_None);
                PyList_SET_ITEM(row, i, Py_None);
            } else {
                PyList_SET_ITEM(row, i, PyFloat_FromDouble((double)dist[i]));
            }
        }
        return row;
    }

    // General path
    if (first_is_int && (Py_ssize_t)g_weights_d.size() < nnz) {
        g_weights_d.resize(nnz);
        for (Py_ssize_t k = 0; k < nnz; ++k) g_weights_d[k] = (double)g_weights_i[k];
    } else if (first_is_int && h_diff == 0) {
        if ((Py_ssize_t)g_weights_d.size() < nnz) g_weights_d.resize(nnz);
        for (Py_ssize_t k = 0; k < nnz; ++k) g_weights_d[k] = (double)g_weights_i[k];
    }

    std::vector<int32_t> u_ptr, u_idx;
    std::vector<double> u_w;
    const int32_t* ptr = indptr;
    const int32_t* idx = indices;
    const double*  w   = g_weights_d.data();

    if (!is_symmetric) {
        std::vector<int32_t> deg(n, 0);
        for (int u = 0; u < n; ++u) {
            for (int32_t k = indptr[u]; k < indptr[u + 1]; ++k) {
                int32_t v = indices[k];
                if (u == v) continue;
                deg[u]++;
                deg[v]++;
            }
        }
        u_ptr.resize(n + 1);
        u_ptr[0] = 0;
        for (int i = 0; i < n; ++i) u_ptr[i + 1] = u_ptr[i] + deg[i];
        int32_t total_e = u_ptr[n];
        u_idx.resize(total_e);
        u_w.resize(total_e);
        std::vector<int32_t> pos(u_ptr.begin(), u_ptr.begin() + n);
        for (int u = 0; u < n; ++u) {
            for (int32_t k = indptr[u]; k < indptr[u + 1]; ++k) {
                int32_t v = indices[k];
                if (u == v) continue;
                double wk = g_weights_d[k];
                int32_t pu = pos[u]++;
                u_idx[pu] = v; u_w[pu] = wk;
                int32_t pv = pos[v]++;
                u_idx[pv] = u; u_w[pv] = wk;
            }
        }
        ptr = u_ptr.data();
        idx = u_idx.data();
        w   = u_w.data();
    }

    const double INF = std::numeric_limits<double>::infinity();
    std::vector<double> dist(n, INF);
    std::vector<HeapNode> heap;
    heap.reserve(n * 2);

    auto push = [&](double d, int32_t u) {
        size_t pos = heap.size();
        heap.push_back({d, u});
        while (pos > 0) {
            size_t parent = (pos - 1) >> 2;
            if (heap[parent].dist <= d) break;
            heap[pos] = heap[parent];
            pos = parent;
        }
        heap[pos] = {d, u};
    };

    auto pop = [&]() -> HeapNode {
        HeapNode top = heap[0];
        HeapNode last = heap.back();
        heap.pop_back();
        size_t sz = heap.size();
        if (sz > 0) {
            size_t pos = 0;
            while (true) {
                size_t c0 = (pos << 2) + 1;
                if (c0 >= sz) break;
                size_t best = c0;
                double best_d = heap[c0].dist;
                size_t cend = (c0 + 4 < sz) ? (c0 + 4) : sz;
                for (size_t c = c0 + 1; c < cend; ++c) {
                    if (heap[c].dist < best_d) {
                        best_d = heap[c].dist;
                        best = c;
                    }
                }
                if (last.dist <= best_d) break;
                heap[pos] = heap[best];
                pos = best;
            }
            heap[pos] = last;
        }
        return top;
    };

    for (int32_t s : sources) {
        if (s >= 0 && s < n && dist[s] != 0.0) {
            dist[s] = 0.0;
            push(0.0, s);
        }
    }

    while (!heap.empty()) {
        HeapNode cur = pop();
        if (cur.dist > dist[cur.node]) continue;
        int32_t u = cur.node;
        double du = cur.dist;
        int32_t p0 = ptr[u], p1 = ptr[u + 1];
        for (int32_t k = p0; k < p1; ++k) {
            int32_t v = idx[k];
            double nd = du + w[k];
            if (nd < dist[v]) {
                dist[v] = nd;
                push(nd, v);
            }
        }
    }

    PyObject* row = PyList_New(n);
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(dist[i])) {
            Py_INCREF(Py_None);
            PyList_SET_ITEM(row, i, Py_None);
        } else {
            PyList_SET_ITEM(row, i, PyFloat_FromDouble(dist[i]));
        }
    }
    return row;
}

static PyMethodDef methods[] = {
    {"solve_dijkstra", solve_dijkstra, METH_VARARGS, "Fast prefetched CSR Dijkstra with Dial buckets"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_dijkstra_ext", nullptr, -1, methods
};

PyMODINIT_FUNC PyInit__dijkstra_ext(void) {
    return PyModule_Create(&moduledef);
}
