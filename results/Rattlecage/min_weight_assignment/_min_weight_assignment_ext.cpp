#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <longintrepr.h>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <cstdint>

static std::vector<double> g_cost, g_v, g_d;
static std::vector<int> g_row2col, g_col2row, g_pred, g_matches;
static std::vector<int> g_in_heap, g_settled;
static int g_cur_tag = 0;

static inline Py_ssize_t fast_pylong(PyObject* o) {
    if (PyLong_CheckExact(o)) {
        Py_ssize_t sz = Py_SIZE(o);
        if (sz == 1) return (Py_ssize_t)((PyLongObject*)o)->ob_digit[0];
        if (sz == 0) return 0;
    }
    return PyLong_AsSsize_t(o);
}

struct Edge {
    int col;
    double w;
};

// Fast indexed 4-ary min-heap (decrease-key in O(log_4 n), zero duplicate entries!)
struct Heap4 {
    std::vector<int> heap;
    std::vector<int> pos; // col -> index in heap

    void ensure(int n) {
        if ((int)pos.size() < n) {
            pos.resize(n);
            heap.reserve(n);
        }
        heap.clear();
    }

    inline bool empty() const { return heap.empty(); }

    inline void sift_up(int idx, const double* __restrict__ d) {
        int col = heap[idx];
        double dc = d[col];
        while (idx > 0) {
            int p = (idx - 1) >> 2;
            int pcol = heap[p];
            if (dc >= d[pcol]) break;
            heap[idx] = pcol;
            pos[pcol] = idx;
            idx = p;
        }
        heap[idx] = col;
        pos[col] = idx;
    }

    inline void push(int col, const double* __restrict__ d) {
        int idx = (int)heap.size();
        heap.push_back(col);
        pos[col] = idx;
        sift_up(idx, d);
    }

    inline void decrease_key(int col, const double* __restrict__ d) {
        sift_up(pos[col], d);
    }

    inline int pop_min(const double* __restrict__ d) {
        int top = heap[0];
        int last = heap.back();
        heap.pop_back();
        int sz = (int)heap.size();
        if (sz > 0) {
            double dl = d[last];
            int idx = 0;
            while (true) {
                int c0 = (idx << 2) + 1;
                if (c0 >= sz) break;
                int best = c0;
                double bd = d[heap[c0]];
                int cend = std::min(sz, c0 + 4);
                for (int c = c0 + 1; c < cend; ++c) {
                    double cd = d[heap[c]];
                    if (cd < bd) { bd = cd; best = c; }
                }
                if (dl <= bd) break;
                int bcol = heap[best];
                heap[idx] = bcol;
                pos[bcol] = idx;
                idx = best;
            }
            heap[idx] = last;
            pos[last] = idx;
        }
        return top;
    }
};

static Heap4 g_heap;

static bool solve_lapjv_fast_pricing(int n, const double* __restrict__ cost,
                                     int* __restrict__ rowsol, int* __restrict__ colsol) {
    const double INF = 1e300;
    const double EPS = 1e-9;

    if ((int)g_v.size() < n) {
        g_v.resize(n); g_d.resize(n); g_pred.resize(n);
        g_matches.resize(n); g_in_heap.assign(n, 0); g_settled.assign(n, 0);
    }
    double* __restrict__ v = g_v.data();
    double* __restrict__ d = g_d.data();
    int* __restrict__ pred = g_pred.data();
    int* __restrict__ matches = g_matches.data();
    int* __restrict__ in_heap = g_in_heap.data();
    int* __restrict__ settled = g_settled.data();

    std::fill(rowsol, rowsol + n, -1);
    std::fill(colsol, colsol + n, -1);
    std::memset(matches, 0, (size_t)n * sizeof(int));

    // Phase 1: Column reduction (contiguous row-major scan)
    for (int j = 0; j < n; ++j) v[j] = INF;
    for (int i = 0; i < n; ++i) {
        const double* __restrict__ ci = cost + (size_t)i * n;
        for (int j = 0; j < n; ++j) {
            if (ci[j] < v[j]) { v[j] = ci[j]; colsol[j] = i; }
        }
    }
    for (int j = n - 1; j >= 0; --j) {
        int i = colsol[j];
        if (i >= 0) {
            if (++matches[i] == 1) rowsol[i] = j;
            else colsol[j] = -1;
        }
    }

    // Phase 2: Reduction transfer
    for (int i = 0; i < n; ++i) {
        if (matches[i] == 1) {
            int j1 = rowsol[i];
            const double* __restrict__ ci = cost + (size_t)i * n;
            double mv = INF;
            for (int j = 0; j < j1; ++j) { double h = ci[j] - v[j]; if (h < mv) mv = h; }
            for (int j = j1 + 1; j < n; ++j) { double h = ci[j] - v[j]; if (h < mv) mv = h; }
            if (mv < INF * 0.5) v[j1] -= mv;
        }
    }

    // Build sparse candidate adjacency: K=28 smallest reduced-cost edges per row!
    std::vector<std::vector<Edge>> adj(n);
    const int K = std::min(n, 28);
    double sample[40];
    for (int i = 0; i < n; ++i) {
        const double* __restrict__ ci = cost + (size_t)i * n;
        auto& ra = adj[i];
        ra.reserve(K + 16);
        if (n <= 40) {
            for (int j = 0; j < n; ++j) {
                if (ci[j] < 1e99) ra.push_back({j, ci[j]});
            }
        } else {
            int stride = std::max(1, n / 40);
            int ns = 0;
            for (int j = (i * 13) % stride; j < n && ns < 40; j += stride) sample[ns++] = ci[j] - v[j];
            int kth = std::min(ns - 1, std::max(2, (K * ns) / n));
            std::nth_element(sample, sample + kth, sample + ns);
            double thr = sample[kth] + EPS;
            for (int j = 0; j < n; ++j) {
                double val = ci[j];
                if (val - v[j] <= thr && val < 1e99) ra.push_back({j, val});
            }
            int mc = rowsol[i];
            if (mc >= 0) {
                bool f = false;
                for (const auto& e : ra) if (e.col == mc) { f = true; break; }
                if (!f) ra.push_back({mc, ci[mc]});
            }
            if ((int)ra.size() < 10) {
                ra.clear();
                std::vector<std::pair<double, int>> tmp(n);
                for (int j = 0; j < n; ++j) tmp[j] = {ci[j] - v[j], j};
                std::nth_element(tmp.begin(), tmp.begin() + K, tmp.end());
                for (int t = 0; t < K; ++t) {
                    int j = tmp[t].second;
                    if (ci[j] < 1e99) ra.push_back({j, ci[j]});
                }
                if (mc >= 0) {
                    bool f = false;
                    for (const auto& e : ra) if (e.col == mc) { f = true; break; }
                    if (!f) ra.push_back({mc, ci[mc]});
                }
            }
        }
    }

    // Sparse Phase 3: Full augmenting row reduction on sparse adj (2 passes!)
    std::vector<int> free_rows;
    free_rows.reserve(n);
    for (int i = 0; i < n; ++i) if (rowsol[i] < 0) free_rows.push_back(i);

    for (int pass = 0; pass < 2 && !free_rows.empty(); ++pass) {
        std::vector<int> next_free;
        next_free.reserve(free_rows.size());
        int k = 0;
        int prev_cnt = (int)free_rows.size();
        int step_cap = prev_cnt * 40 + 256;
        int steps = 0;
        while (k < prev_cnt) {
            int i = free_rows[k++];
            const auto& ra = adj[i];
            if (ra.empty()) { next_free.push_back(i); continue; }
            double u1 = INF, u2 = INF;
            int j1 = -1, j2 = -1;
            for (const auto& e : ra) {
                double h = e.w - v[e.col];
                if (h < u2) {
                    if (h >= u1) { u2 = h; j2 = e.col; }
                    else { u2 = u1; j2 = j1; u1 = h; j1 = e.col; }
                }
            }
            if (j1 < 0) { next_free.push_back(i); continue; }
            int i0 = colsol[j1];
            double diff = u2 - u1;
            if (diff > 1e-12 && u2 < INF * 0.5) {
                v[j1] -= diff;
            } else if (i0 >= 0 && j2 >= 0) {
                j1 = j2;
                i0 = colsol[j1];
            }
            rowsol[i] = j1;
            colsol[j1] = i;
            if (i0 >= 0) {
                rowsol[i0] = -1;
                if (diff > 1e-12 && u2 < INF * 0.5 && ++steps < step_cap) {
                    free_rows[--k] = i0;
                } else {
                    next_free.push_back(i0);
                }
            }
        }
        free_rows.swap(next_free);
    }

    // Sparse Phase 4: Indexed 4-ary heap Dijkstra + immediate zero-cost exit + dynamic tree expansion!
    std::vector<int> ready, touched_rows;
    ready.reserve(n);
    touched_rows.reserve(n);

    auto run_augment = [&](const std::vector<int>& rows_to_aug) -> bool {
        for (int freerow : rows_to_aug) {
            if (rowsol[freerow] >= 0) continue;
            int tag = ++g_cur_tag;
            if (tag > 1000000000) {
                std::fill(in_heap, in_heap + n, 0);
                std::fill(settled, settled + n, 0);
                g_cur_tag = tag = 1;
            }
            g_heap.ensure(n);
            ready.clear();
            touched_rows.clear();
            touched_rows.push_back(freerow);

            for (const auto& e : adj[freerow]) {
                int j = e.col;
                d[j] = e.w - v[j];
                pred[j] = freerow;
                in_heap[j] = tag;
                g_heap.push(j, d);
            }

            int endofpath = -1;
            double min_d = INF;

            while (endofpath < 0) {
                if (g_heap.empty()) {
                    // Dynamic tree expansion: scan ONLY touched_rows over unsettled cols
                    double best_rc = INF;
                    for (int ri : touched_rows) {
                        double hi = (ri == freerow) ? 0.0 : (cost[(size_t)ri * n + rowsol[ri]] - v[rowsol[ri]] - d[rowsol[ri]]);
                        const double* ci = cost + (size_t)ri * n;
                        for (int j = 0; j < n; ++j) {
                            if (settled[j] != tag && ci[j] < 1e99) {
                                double nd = ci[j] - v[j] - hi;
                                if (nd < best_rc) best_rc = nd;
                            }
                        }
                    }
                    if (best_rc >= INF * 0.5) return false;
                    double margin = best_rc + 1e-6;
                    for (int ri : touched_rows) {
                        double hi = (ri == freerow) ? 0.0 : (cost[(size_t)ri * n + rowsol[ri]] - v[rowsol[ri]] - d[rowsol[ri]]);
                        const double* ci = cost + (size_t)ri * n;
                        for (int j = 0; j < n; ++j) {
                            if (settled[j] != tag && ci[j] < 1e99) {
                                double nd = ci[j] - v[j] - hi;
                                if (nd <= margin) {
                                    adj[ri].push_back({j, ci[j]});
                                    if (in_heap[j] != tag) {
                                        d[j] = nd; pred[j] = ri;
                                        in_heap[j] = tag;
                                        g_heap.push(j, d);
                                    } else if (nd < d[j]) {
                                        d[j] = nd; pred[j] = ri;
                                        g_heap.decrease_key(j, d);
                                    }
                                }
                            }
                        }
                    }
                }

                int j1 = g_heap.pop_min(d);
                min_d = d[j1];
                if (colsol[j1] < 0) {
                    endofpath = j1;
                    break;
                }
                settled[j1] = tag;
                ready.push_back(j1);
                int i = colsol[j1];
                touched_rows.push_back(i);
                double h = cost[(size_t)i * n + j1] - v[j1] - min_d;

                for (const auto& e : adj[i]) {
                    int j2 = e.col;
                    if (settled[j2] == tag) continue;
                    double nd = e.w - v[j2] - h;
                    if (nd <= min_d + 1e-12 && colsol[j2] < 0) {
                        // Immediate zero-step hit on unassigned column!
                        pred[j2] = i;
                        endofpath = j2;
                        break;
                    }
                    if (in_heap[j2] != tag) {
                        d[j2] = nd;
                        pred[j2] = i;
                        in_heap[j2] = tag;
                        g_heap.push(j2, d);
                    } else if (nd < d[j2] - 1e-13) {
                        d[j2] = nd;
                        pred[j2] = i;
                        g_heap.decrease_key(j2, d);
                    }
                }
            }

            // Update duals for settled columns
            for (int j1 : ready) v[j1] += d[j1] - min_d;

            // Augment path
            int j = endofpath;
            while (true) {
                int i = pred[j];
                colsol[j] = i;
                int pj = rowsol[i];
                rowsol[i] = j;
                if (i == freerow) break;
                j = pj;
            }
        }
        return true;
    };

    if (!run_augment(free_rows)) return false;

    // Pricing loop: full-matrix dual feasibility certificate!
    std::vector<int> viol;
    viol.reserve(n);
    for (int round = 0; round < 32; ++round) {
        viol.clear();
        for (int i = 0; i < n; ++i) {
            int mc = rowsol[i];
            double ui = cost[(size_t)i * n + mc] - v[mc];
            const double* __restrict__ ci = cost + (size_t)i * n;
            double mrc = ui;
            for (int j = 0; j < n; ++j) {
                double rc = ci[j] - v[j];
                if (rc < mrc) mrc = rc;
            }
            if (mrc < ui - EPS) {
                double cut = ui - EPS;
                auto& ra = adj[i];
                for (int j = 0; j < n; ++j) {
                    if (ci[j] - v[j] < cut) {
                        bool ex = false;
                        for (const auto& e : ra) if (e.col == j) { ex = true; break; }
                        if (!ex) ra.push_back({j, ci[j]});
                    }
                }
                colsol[mc] = -1;
                rowsol[i] = -1;
                viol.push_back(i);
            }
        }
        if (viol.empty()) return true;
        if (!run_augment(viol)) return false;
    }

    return false;
}

static PyObject* solve_assignment(PyObject* self, PyObject* args) {
    PyObject *data_obj, *indices_obj, *indptr_obj;
    int n, m;
    if (!PyArg_ParseTuple(args, "OOOii", &data_obj, &indices_obj, &indptr_obj, &n, &m)) {
        return NULL;
    }
    if (n != m || n <= 0) {
        Py_RETURN_NONE;
    }

    PyObject* data_seq = PySequence_Fast(data_obj, "data");
    PyObject* idx_seq = PySequence_Fast(indices_obj, "indices");
    PyObject* ptr_seq = PySequence_Fast(indptr_obj, "indptr");
    if (!data_seq || !idx_seq || !ptr_seq) {
        Py_XDECREF(data_seq); Py_XDECREF(idx_seq); Py_XDECREF(ptr_seq);
        return NULL;
    }

    Py_ssize_t nnz = PySequence_Fast_GET_SIZE(data_seq);
    PyObject** d_items = PySequence_Fast_ITEMS(data_seq);
    PyObject** i_items = PySequence_Fast_ITEMS(idx_seq);
    PyObject** p_items = PySequence_Fast_ITEMS(ptr_seq);

    const double BIG = 1e100;
    size_t nn = (size_t)n * n;
    if ((double)nnz < 0.15 * (double)nn && n > 500) {
        Py_DECREF(data_seq); Py_DECREF(idx_seq); Py_DECREF(ptr_seq);
        Py_RETURN_NONE;
    }
    if (g_cost.size() < nn) g_cost.resize(nn);
    double* __restrict__ cost = g_cost.data();

    bool full_dense = true;
    for (int r = 0; r < n; ++r) {
        Py_ssize_t start = fast_pylong(p_items[r]);
        Py_ssize_t end = fast_pylong(p_items[r + 1]);
        double* __restrict__ row_dst = cost + (size_t)r * n;
        if (end - start == n) {
            for (Py_ssize_t j = 0; j < n; ++j) {
                Py_ssize_t k = start + j;
                PyObject* dv = d_items[k];
                double val = PyFloat_CheckExact(dv) ? PyFloat_AS_DOUBLE(dv) : PyFloat_AsDouble(dv);
                Py_ssize_t c = fast_pylong(i_items[k]);
                row_dst[c] = val;
            }
        } else {
            full_dense = false;
            std::fill(row_dst, row_dst + n, BIG);
            for (Py_ssize_t k = start; k < end; ++k) {
                PyObject* dv = d_items[k];
                double val = PyFloat_CheckExact(dv) ? PyFloat_AS_DOUBLE(dv) : PyFloat_AsDouble(dv);
                Py_ssize_t c = fast_pylong(i_items[k]);
                row_dst[c] = val;
            }
        }
    }

    Py_DECREF(data_seq);
    Py_DECREF(idx_seq);
    Py_DECREF(ptr_seq);
    if (PyErr_Occurred()) return NULL;

    if ((int)g_row2col.size() < n) { g_row2col.resize(n); g_col2row.resize(n); }
    if (!solve_lapjv_fast_pricing(n, cost, g_row2col.data(), g_col2row.data())) {
        Py_RETURN_NONE;
    }

    if (!full_dense) {
        for (int i = 0; i < n; ++i) {
            if (cost[(size_t)i * n + g_row2col[i]] >= BIG * 0.5) {
                Py_RETURN_NONE;
            }
        }
    }

    PyObject* row_list = PyList_New(n);
    PyObject* col_list = PyList_New(n);
    for (int i = 0; i < n; ++i) {
        PyList_SET_ITEM(row_list, i, PyLong_FromLong(i));
        PyList_SET_ITEM(col_list, i, PyLong_FromLong(g_row2col[i]));
    }
    PyObject* tup = PyTuple_New(2);
    PyTuple_SET_ITEM(tup, 0, row_list);
    PyTuple_SET_ITEM(tup, 1, col_list);
    return tup;
}

static PyMethodDef Methods[] = {
    {"solve_assignment", solve_assignment, METH_VARARGS, "Fast exact pricing + 4-ary heap sparse LAPJV."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_min_weight_assignment_ext",
    NULL,
    -1,
    Methods
};

PyMODINIT_FUNC PyInit__min_weight_assignment_ext(void) {
    return PyModule_Create(&moduledef);
}
