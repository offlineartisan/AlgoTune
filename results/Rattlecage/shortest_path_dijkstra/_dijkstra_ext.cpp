#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cstdint>
#include <cmath>
#include <limits>
#include <vector>
#include <algorithm>
#include <cstring>

struct EdgeI {
    int32_t v;
    int32_t w;
};

struct EdgeD {
    int32_t v;
    double w;
};

// Persistent module-level PyFloat cache for small integer distances 0..4096!
static std::vector<PyObject*> g_fcache;
static std::vector<int32_t> g_dist_i;

static void ensure_fcache(int32_t lim) {
    if ((int32_t)g_fcache.size() <= lim) {
        int32_t old = (int32_t)g_fcache.size();
        g_fcache.resize(lim + 1);
        for (int32_t i = old; i <= lim; ++i) {
            g_fcache[i] = PyFloat_FromDouble((double)i);
        }
    }
}

static PyObject* apsp_dijkstra(PyObject* self, PyObject* args) {
    PyObject *data_obj, *indices_obj, *indptr_obj;
    int n;
    if (!PyArg_ParseTuple(args, "OOOi", &data_obj, &indices_obj, &indptr_obj, &n)) {
        return nullptr;
    }
    if (n <= 0) return PyList_New(0);
    if (!PyList_CheckExact(data_obj) || !PyList_CheckExact(indices_obj) || !PyList_CheckExact(indptr_obj)) {
        Py_RETURN_NONE;
    }
    if (PyList_GET_SIZE(indptr_obj) != n + 1) Py_RETURN_NONE;
    Py_ssize_t nnz = PyList_GET_SIZE(data_obj);
    if (PyList_GET_SIZE(indices_obj) != nnz) Py_RETURN_NONE;

    PyObject** p_data = ((PyListObject*)data_obj)->ob_item;
    PyObject** p_idx = ((PyListObject*)indices_obj)->ob_item;
    PyObject** p_ptr = ((PyListObject*)indptr_obj)->ob_item;

    std::vector<int32_t> indptr(n + 1);
    for (int i = 0; i <= n; ++i) {
        long v = PyLong_AsLong(p_ptr[i]);
        if (v < 0 || v > nnz) { PyErr_Clear(); Py_RETURN_NONE; }
        indptr[i] = (int32_t)v;
    }

    std::vector<int32_t> indices(nnz);
    std::vector<double> weights(nnz);
    bool all_small_int = true;
    int32_t max_w_int = 0;

    for (Py_ssize_t i = 0; i < nnz; ++i) {
        long col = PyLong_AsLong(p_idx[i]);
        if ((unsigned long)col >= (unsigned long)n) { PyErr_Clear(); Py_RETURN_NONE; }
        indices[i] = (int32_t)col;

        PyObject* obj = p_data[i];
        double w;
        if (PyLong_CheckExact(obj)) {
            long lv = PyLong_AsLong(obj);
            if (lv < 0) { PyErr_Clear(); Py_RETURN_NONE; }
            w = (double)lv;
            if (lv > 4096) all_small_int = false;
            else if ((int32_t)lv > max_w_int) max_w_int = (int32_t)lv;
        } else if (PyFloat_CheckExact(obj)) {
            w = PyFloat_AS_DOUBLE(obj);
            if (!(w >= 0.0)) Py_RETURN_NONE;
            double rw = std::floor(w);
            if (w != rw || w > 4096.0) all_small_int = false;
            else if ((int32_t)rw > max_w_int) max_w_int = (int32_t)rw;
        } else {
            w = PyFloat_AsDouble(obj);
            if (PyErr_Occurred() || !(w >= 0.0)) { PyErr_Clear(); Py_RETURN_NONE; }
            all_small_int = false;
        }
        weights[i] = w;
    }

    if (all_small_int && max_w_int > 0) {
        constexpr int32_t INF = 0x3f3f3f3f;
        // Build flat CSR symmetrized graph with ZERO per-vertex vector allocations!
        // Step 1: count symmetrized degree upper bound
        std::vector<int32_t> deg(n, 0);
        std::vector<int32_t> row_w(n, 0);
        std::vector<int32_t> touched;
        touched.reserve(n);
        std::vector<int32_t> dir_u, dir_v, dir_w;
        dir_u.reserve(nnz); dir_v.reserve(nnz); dir_w.reserve(nnz);

        for (int u = 0; u < n; ++u) {
            touched.clear();
            int32_t st = indptr[u], en = indptr[u + 1];
            for (int32_t e = st; e < en; ++e) {
                int32_t v = indices[e];
                int32_t w = (int32_t)weights[e];
                if (v == u || w == 0) continue;
                if (row_w[v] == 0) touched.push_back(v);
                row_w[v] += w;
            }
            for (int32_t v : touched) {
                int32_t w = row_w[v];
                row_w[v] = 0;
                if (w > 4096) { all_small_int = false; break; }
                if (w > max_w_int) max_w_int = w;
                dir_u.push_back(u); dir_v.push_back(v); dir_w.push_back(w);
                deg[u]++; deg[v]++;
            }
            if (!all_small_int) break;
        }

        if (all_small_int) {
            std::vector<int32_t> raw_head(n + 1, 0);
            for (int i = 0; i < n; ++i) raw_head[i + 1] = raw_head[i] + deg[i];
            std::vector<EdgeI> raw_edges(raw_head[n]);
            std::vector<int32_t> cur = raw_head;
            for (size_t i = 0; i < dir_u.size(); ++i) {
                int32_t u = dir_u[i], v = dir_v[i], w = dir_w[i];
                raw_edges[cur[u]++] = {v, w};
                raw_edges[cur[v]++] = {u, w};
            }

            // Deduplicate symmetrized edges into flat adj_edges + keep lightest K edges in front (partial_sort!)
            std::vector<int32_t> best_w(n, INF);
            std::vector<int32_t> adj_head(n + 1, 0);
            std::vector<EdgeI> adj_edges;
            adj_edges.reserve(nnz + n);
            constexpr int K_PRUNE = 24;

            for (int u = 0; u < n; ++u) {
                adj_head[u] = (int32_t)adj_edges.size();
                touched.clear();
                for (int32_t e = raw_head[u]; e < raw_head[u + 1]; ++e) {
                    int32_t v = raw_edges[e].v, w = raw_edges[e].w;
                    if (best_w[v] == INF) touched.push_back(v);
                    if (w < best_w[v]) best_w[v] = w;
                }
                int32_t start = (int32_t)adj_edges.size();
                for (int32_t v : touched) {
                    adj_edges.push_back({v, best_w[v]});
                    best_w[v] = INF;
                }
                int32_t sz = (int32_t)adj_edges.size() - start;
                if (sz > K_PRUNE) {
                    std::nth_element(adj_edges.begin() + start, adj_edges.begin() + start + K_PRUNE,
                                     adj_edges.begin() + start + sz,
                                     [](const EdgeI& a, const EdgeI& b) { return a.w < b.w; });
                }
            }
            adj_head[n] = (int32_t)adj_edges.size();

            // Exact 2-hop redundant edge pruning!
            std::vector<int32_t> min2(n, INF);
            std::vector<int32_t> head(n + 1, 0);
            std::vector<EdgeI> pruned_edges;
            pruned_edges.reserve(adj_edges.size() / 4 + n);

            for (int u = 0; u < n; ++u) {
                head[u] = (int32_t)pruned_edges.size();
                int32_t st = adj_head[u], en = adj_head[u + 1];
                if (st == en) continue;
                int32_t ku = std::min(en - st, K_PRUNE);
                touched.clear();
                for (int32_t i = 0; i < ku; ++i) {
                    int32_t k = adj_edges[st + i].v;
                    int32_t wuk = adj_edges[st + i].w;
                    int32_t kst = adj_head[k], ken = adj_head[k + 1];
                    int32_t kk = std::min(ken - kst, K_PRUNE);
                    for (int32_t j = 0; j < kk; ++j) {
                        int32_t v = adj_edges[kst + j].v;
                        int32_t d2 = wuk + adj_edges[kst + j].w;
                        if (min2[v] == INF) touched.push_back(v);
                        if (d2 < min2[v]) min2[v] = d2;
                    }
                }
                for (int32_t e = st; e < en; ++e) {
                    if (adj_edges[e].w <= min2[adj_edges[e].v]) {
                        pruned_edges.push_back(adj_edges[e]);
                    }
                }
                for (int32_t v : touched) min2[v] = INF;
            }
            head[n] = (int32_t)pruned_edges.size();

            // Dial's algorithm with circular bucket array + bitset
            int32_t B = 1;
            while (B <= max_w_int + 1) B <<= 1;
            int32_t B_mask = B - 1;
            int32_t BW = (B + 63) >> 6;

            std::vector<int32_t> b_head(B, -1);
            std::vector<int32_t> b_next(n, -1);
            std::vector<int32_t> b_prev(n, -1);
            std::vector<uint64_t> b_nonempty(BW, 0ULL);

            if (g_dist_i.size() < (size_t)n * n) g_dist_i.resize((size_t)n * n);
            std::memset(g_dist_i.data(), 0x3f, (size_t)n * n * sizeof(int32_t));

            auto bucket_push = [&](int32_t b, int32_t v) {
                int32_t h = b_head[b];
                b_next[v] = h;
                b_prev[v] = -1;
                if (h >= 0) b_prev[h] = v;
                b_head[b] = v;
                b_nonempty[b >> 6] |= (1ULL << (b & 63));
            };
            auto bucket_remove = [&](int32_t b, int32_t v) {
                int32_t p = b_prev[v], nx = b_next[v];
                if (p >= 0) b_next[p] = nx;
                else {
                    b_head[b] = nx;
                    if (nx < 0) b_nonempty[b >> 6] &= ~(1ULL << (b & 63));
                }
                if (nx >= 0) b_prev[nx] = p;
            };

            const EdgeI* edges_ptr = pruned_edges.data();
            const int32_t* head_ptr = head.data();
            int32_t global_max_dist = 0;

            for (int s = 0; s < n; ++s) {
                int32_t* d = &g_dist_i[(size_t)s * n];
                d[s] = 0;
                bucket_push(0, s);
                int32_t cur_b = 0;
                int32_t in_q = 1;

                while (in_q > 0) {
                    if (b_head[cur_b] < 0) {
                        int32_t w_idx = cur_b >> 6;
                        uint64_t mask = b_nonempty[w_idx] & (~0ULL << (cur_b & 63));
                        if (mask) {
                            cur_b = (w_idx << 6) + __builtin_ctzll(mask);
                        } else {
                            int32_t found = -1;
                            for (int32_t step = 1; step <= BW; ++step) {
                                int32_t wi = (w_idx + step) & (BW - 1);
                                if (b_nonempty[wi]) {
                                    found = (wi << 6) + __builtin_ctzll(b_nonempty[wi]);
                                    break;
                                }
                            }
                            cur_b = found;
                        }
                    }
                    int32_t u = b_head[cur_b];
                    bucket_remove(cur_b, u);
                    --in_q;
                    int32_t du = d[u];
                    if (du > global_max_dist) global_max_dist = du;

                    int32_t st = head_ptr[u], en = head_ptr[u + 1];
                    for (int32_t e = st; e < en; ++e) {
                        int32_t v = edges_ptr[e].v;
                        int32_t nd = du + edges_ptr[e].w;
                        int32_t old_d = d[v];
                        if (nd < old_d) {
                            if (old_d != INF) {
                                bucket_remove(old_d & B_mask, v);
                            } else {
                                ++in_q;
                            }
                            d[v] = nd;
                            bucket_push(nd & B_mask, v);
                        }
                    }
                }
            }

            int32_t cache_lim = std::min(global_max_dist, 65536);
            ensure_fcache(cache_lim);
            PyObject** fcache = g_fcache.data();

            PyObject* outer = PyList_New(n);
            for (int i = 0; i < n; ++i) {
                PyObject* row = PyList_New(n);
                PyObject** ritems = ((PyListObject*)row)->ob_item;
                const int32_t* d = &g_dist_i[(size_t)i * n];
                for (int j = 0; j < n; ++j) {
                    int32_t val = d[j];
                    PyObject* cell;
                    if (val == INF) {
                        Py_INCREF(Py_None);
                        cell = Py_None;
                    } else if (val <= cache_lim) {
                        cell = fcache[val];
                        Py_INCREF(cell);
                    } else {
                        cell = PyFloat_FromDouble((double)val);
                    }
                    ritems[j] = cell;
                }
                PyList_SET_ITEM(outer, i, row);
            }
            return outer;
        }
    }

    // General double-weight undirected Dijkstra with 4-ary heap + 2-hop pruning
    {
        const double INF = std::numeric_limits<double>::infinity();
        std::vector<std::vector<EdgeD>> raw(n);
        std::vector<double> row_w(n, 0.0);
        std::vector<int32_t> touched;
        touched.reserve(n);

        for (int u = 0; u < n; ++u) {
            touched.clear();
            int32_t st = indptr[u], en = indptr[u + 1];
            for (int32_t e = st; e < en; ++e) {
                int32_t v = indices[e];
                double w = weights[e];
                if (v == u || w == 0.0) continue;
                if (row_w[v] == 0.0) touched.push_back(v);
                row_w[v] += w;
            }
            for (int32_t v : touched) {
                double w = row_w[v];
                row_w[v] = 0.0;
                raw[u].push_back({v, w});
                raw[v].push_back({u, w});
            }
        }

        std::vector<double> best_w(n, INF);
        std::vector<std::vector<EdgeD>> adj(n);
        for (int u = 0; u < n; ++u) {
            touched.clear();
            for (const auto& e : raw[u]) {
                if (best_w[e.v] == INF) touched.push_back(e.v);
                if (e.w < best_w[e.v]) best_w[e.v] = e.w;
            }
            auto& au = adj[u];
            au.reserve(touched.size());
            for (int32_t v : touched) {
                au.push_back({v, best_w[v]});
                best_w[v] = INF;
            }
            std::sort(au.begin(), au.end(), [](const EdgeD& a, const EdgeD& b) { return a.w < b.w; });
        }

        constexpr int K_PRUNE = 24;
        std::vector<double> min2(n, INF);
        std::vector<int32_t> head(n + 1, 0);
        std::vector<EdgeD> pruned_edges;
        pruned_edges.reserve(nnz / 4 + n);
        for (int u = 0; u < n; ++u) {
            head[u] = (int32_t)pruned_edges.size();
            const auto& au = adj[u];
            if (au.empty()) continue;
            int ku = std::min((int)au.size(), K_PRUNE);
            touched.clear();
            for (int i = 0; i < ku; ++i) {
                int32_t k = au[i].v;
                double wuk = au[i].w;
                const auto& ak = adj[k];
                int kk = std::min((int)ak.size(), K_PRUNE);
                for (int j = 0; j < kk; ++j) {
                    int32_t v = ak[j].v;
                    double d2 = wuk + ak[j].w;
                    if (min2[v] == INF) touched.push_back(v);
                    if (d2 < min2[v]) min2[v] = d2;
                }
            }
            for (const auto& e : au) {
                if (e.w <= min2[e.v] * (1.0 + 1e-12)) pruned_edges.push_back(e);
            }
            for (int32_t v : touched) min2[v] = INF;
        }
        head[n] = (int32_t)pruned_edges.size();

        struct HeapItem { double d; int32_t v; };
        std::vector<HeapItem> heap;
        heap.reserve(n * 2);
        std::vector<double> dist_all((size_t)n * n, INF);
        const EdgeD* edges_ptr = pruned_edges.data();
        const int32_t* head_ptr = head.data();

        auto hpush = [&](double d, int32_t v) {
            int i = (int)heap.size();
            heap.push_back({d, v});
            while (i > 0) {
                int p = (i - 1) >> 2;
                if (heap[p].d <= d) break;
                heap[i] = heap[p];
                i = p;
            }
            heap[i] = {d, v};
        };
        auto hpop = [&]() -> HeapItem {
            HeapItem res = heap[0];
            HeapItem last = heap.back();
            heap.pop_back();
            int sz = (int)heap.size();
            if (sz > 0) {
                int i = 0;
                while (true) {
                    int c = (i << 2) + 1;
                    if (c >= sz) break;
                    int best_c = c;
                    double best_d = heap[c].d;
                    int lim = std::min(c + 4, sz);
                    for (int j = c + 1; j < lim; ++j) {
                        if (heap[j].d < best_d) { best_d = heap[j].d; best_c = j; }
                    }
                    if (last.d <= best_d) break;
                    heap[i] = heap[best_c];
                    i = best_c;
                }
                heap[i] = last;
            }
            return res;
        };

        for (int s = 0; s < n; ++s) {
            double* d = &dist_all[(size_t)s * n];
            d[s] = 0.0;
            heap.clear();
            hpush(0.0, s);
            while (!heap.empty()) {
                HeapItem top = hpop();
                if (top.d > d[top.v]) continue;
                int32_t u = top.v;
                double du = top.d;
                int32_t st = head_ptr[u], en = head_ptr[u + 1];
                for (int32_t e = st; e < en; ++e) {
                    int32_t v = edges_ptr[e].v;
                    double nd = du + edges_ptr[e].w;
                    if (nd < d[v]) {
                        d[v] = nd;
                        hpush(nd, v);
                    }
                }
            }
        }

        PyObject* outer = PyList_New(n);
        for (int i = 0; i < n; ++i) {
            PyObject* row = PyList_New(n);
            const double* d = &dist_all[(size_t)i * n];
            for (int j = 0; j < n; ++j) {
                double val = d[j];
                if (std::isinf(val)) {
                    Py_INCREF(Py_None);
                    PyList_SET_ITEM(row, j, Py_None);
                } else {
                    PyList_SET_ITEM(row, j, PyFloat_FromDouble(val));
                }
            }
            PyList_SET_ITEM(outer, i, row);
        }
        return outer;
    }
}

static PyMethodDef Methods[] = {
    {"apsp_dijkstra", apsp_dijkstra, METH_VARARGS, "Fast flat-CSR 2-hop-pruned Dial APSP Dijkstra"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_dijkstra_ext", nullptr, -1, Methods
};

PyMODINIT_FUNC PyInit__dijkstra_ext(void) {
    return PyModule_Create(&moduledef);
}
