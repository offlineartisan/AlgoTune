#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

struct EdgeLL {
    int to;
    int rev;
    long long cap;
    long long cost;
    long long orig_cap;
    int orig_u;
};

struct EdgeD {
    int to;
    int rev;
    double cap;
    double cost;
    double orig_cap;
    int orig_u;
};

static PyObject *fast_mcmf(PyObject *self, PyObject *args) {
    PyObject *cap_obj, *cost_obj;
    int s, t;
    if (!PyArg_ParseTuple(args, "OOii", &cap_obj, &cost_obj, &s, &t)) {
        return NULL;
    }

    if (!PyList_Check(cap_obj) || !PyList_Check(cost_obj)) {
        Py_RETURN_NONE;
    }
    int n = (int)PyList_GET_SIZE(cap_obj);
    if (n == 0 || (int)PyList_GET_SIZE(cost_obj) != n || s < 0 || s >= n || t < 0 || t >= n) {
        Py_RETURN_NONE;
    }

    // Try fast integer path first
    bool all_int = true;
    std::vector<std::vector<EdgeLL>> adj_ll(n);
    std::vector<std::vector<EdgeD>> adj_d;
    bool has_neg_cost = false;

    for (int i = 0; i < n && all_int; ++i) {
        PyObject *cap_row = PyList_GET_ITEM(cap_obj, i);
        PyObject *cost_row = PyList_GET_ITEM(cost_obj, i);
        if (!PyList_Check(cap_row) || !PyList_Check(cost_row) ||
            (int)PyList_GET_SIZE(cap_row) != n || (int)PyList_GET_SIZE(cost_row) != n) {
            Py_RETURN_NONE;
        }
        PyObject **cap_items = ((PyListObject *)cap_row)->ob_item;
        PyObject **cost_items = ((PyListObject *)cost_row)->ob_item;
        for (int j = 0; j < n; ++j) {
            PyObject *co = cap_items[j];
            if (!PyLong_CheckExact(co)) {
                all_int = false;
                break;
            }
            long long c = PyLong_AsLongLong(co);
            if (c > 0) {
                PyObject *wo = cost_items[j];
                if (!PyLong_CheckExact(wo)) {
                    all_int = false;
                    break;
                }
                long long w = PyLong_AsLongLong(wo);
                if (w < 0) has_neg_cost = true;
                int rev_j = (int)adj_ll[j].size();
                int rev_i = (int)adj_ll[i].size();
                adj_ll[i].push_back({j, rev_j, c, w, c, i});
                adj_ll[j].push_back({i, rev_i, 0, -w, 0, -1});
            }
        }
    }

    if (all_int && s != t) {
        const long long INF = std::numeric_limits<long long>::max() / 4;
        std::vector<long long> pi(n, 0);
        if (has_neg_cost) {
            // SPFA for initial potentials
            std::vector<long long> d(n, INF);
            std::vector<uint8_t> inq(n, 0);
            std::vector<int> q;
            q.reserve(n * 4);
            d[s] = 0;
            q.push_back(s);
            inq[s] = 1;
            for (size_t head = 0; head < q.size(); ++head) {
                int u = q[head];
                inq[u] = 0;
                for (const auto &e : adj_ll[u]) {
                    if (e.cap > 0 && d[u] + e.cost < d[e.to]) {
                        d[e.to] = d[u] + e.cost;
                        if (!inq[e.to]) {
                            inq[e.to] = 1;
                            q.push_back(e.to);
                        }
                    }
                }
            }
            for (int i = 0; i < n; ++i) {
                if (d[i] < INF) pi[i] = d[i];
            }
        }

        std::vector<long long> dist(n);
        std::vector<int> prev_v(n);
        std::vector<int> prev_e(n);
        std::vector<uint8_t> vis(n);

        while (true) {
            std::fill(dist.begin(), dist.end(), INF);
            std::fill(vis.begin(), vis.end(), 0);
            dist[s] = 0;

            // Dense O(V^2) Dijkstra (optimal for small V <= 512 with high edge density)
            for (int iter = 0; iter < n; ++iter) {
                int u = -1;
                long long best = INF;
                for (int i = 0; i < n; ++i) {
                    if (!vis[i] && dist[i] < best) {
                        best = dist[i];
                        u = i;
                    }
                }
                if (u == -1) break;
                vis[u] = 1;
                long long du = dist[u];
                long long piu = pi[u];
                const auto &edges = adj_ll[u];
                int deg = (int)edges.size();
                for (int ei = 0; ei < deg; ++ei) {
                    const EdgeLL &e = edges[ei];
                    if (e.cap > 0) {
                        long long nd = du + e.cost + piu - pi[e.to];
                        if (nd < dist[e.to]) {
                            dist[e.to] = nd;
                            prev_v[e.to] = u;
                            prev_e[e.to] = ei;
                        }
                    }
                }
            }

            if (dist[t] == INF) break;
            for (int i = 0; i < n; ++i) {
                if (dist[i] < INF) pi[i] += dist[i];
            }

            long long push = INF;
            for (int v = t; v != s; v = prev_v[v]) {
                long long c = adj_ll[prev_v[v]][prev_e[v]].cap;
                if (c < push) push = c;
            }
            for (int v = t; v != s; v = prev_v[v]) {
                EdgeLL &e = adj_ll[prev_v[v]][prev_e[v]];
                e.cap -= push;
                adj_ll[v][e.rev].cap += push;
            }
        }

        // Build n x n Python list-of-lists reusing a single zero PyLong
        PyObject *zero = PyLong_FromLong(0);
        PyObject *res = PyList_New(n);
        if (!res) { Py_DECREF(zero); return NULL; }
        for (int i = 0; i < n; ++i) {
            PyObject *row = PyList_New(n);
            for (int j = 0; j < n; ++j) {
                Py_INCREF(zero);
                PyList_SET_ITEM(row, j, zero);
            }
            for (const auto &e : adj_ll[i]) {
                if (e.orig_u == i) {
                    long long flow = e.orig_cap - e.cap;
                    if (flow > 0) {
                        Py_DECREF(zero);
                        PyList_SET_ITEM(row, e.to, PyLong_FromLongLong(flow));
                    }
                }
            }
            PyList_SET_ITEM(res, i, row);
        }
        Py_DECREF(zero);
        return res;
    }

    if (all_int && s == t) {
        PyObject *zero = PyLong_FromLong(0);
        PyObject *res = PyList_New(n);
        for (int i = 0; i < n; ++i) {
            PyObject *row = PyList_New(n);
            for (int j = 0; j < n; ++j) {
                Py_INCREF(zero);
                PyList_SET_ITEM(row, j, zero);
            }
            PyList_SET_ITEM(res, i, row);
        }
        Py_DECREF(zero);
        return res;
    }

    // Float fallback
    adj_d.assign(n, {});
    has_neg_cost = false;
    for (int i = 0; i < n; ++i) {
        PyObject *cap_row = PyList_GET_ITEM(cap_obj, i);
        PyObject *cost_row = PyList_GET_ITEM(cost_obj, i);
        for (int j = 0; j < n; ++j) {
            double c = PyFloat_AsDouble(PyList_GET_ITEM(cap_row, j));
            if (c > 1e-12) {
                double w = PyFloat_AsDouble(PyList_GET_ITEM(cost_row, j));
                if (w < 0.0) has_neg_cost = true;
                int rev_j = (int)adj_d[j].size();
                int rev_i = (int)adj_d[i].size();
                adj_d[i].push_back({j, rev_j, c, w, c, i});
                adj_d[j].push_back({i, rev_i, 0.0, -w, 0.0, -1});
            }
        }
    }
    if (PyErr_Occurred()) return NULL;

    const double INF_D = 1e300;
    std::vector<double> pi(n, 0.0);
    if (has_neg_cost && s != t) {
        std::vector<double> d(n, INF_D);
        std::vector<uint8_t> inq(n, 0);
        std::vector<int> q;
        d[s] = 0.0; q.push_back(s); inq[s] = 1;
        for (size_t head = 0; head < q.size(); ++head) {
            int u = q[head]; inq[u] = 0;
            for (const auto &e : adj_d[u]) {
                if (e.cap > 1e-12 && d[u] + e.cost + 1e-12 < d[e.to]) {
                    d[e.to] = d[u] + e.cost;
                    if (!inq[e.to]) { inq[e.to] = 1; q.push_back(e.to); }
                }
            }
        }
        for (int i = 0; i < n; ++i) if (d[i] < INF_D * 0.5) pi[i] = d[i];
    }

    if (s != t) {
        std::vector<double> dist(n);
        std::vector<int> prev_v(n), prev_e(n);
        std::vector<uint8_t> vis(n);
        while (true) {
            std::fill(dist.begin(), dist.end(), INF_D);
            std::fill(vis.begin(), vis.end(), 0);
            dist[s] = 0.0;
            for (int iter = 0; iter < n; ++iter) {
                int u = -1;
                double best = INF_D;
                for (int i = 0; i < n; ++i) {
                    if (!vis[i] && dist[i] < best) { best = dist[i]; u = i; }
                }
                if (u == -1) break;
                vis[u] = 1;
                for (int ei = 0; ei < (int)adj_d[u].size(); ++ei) {
                    const EdgeD &e = adj_d[u][ei];
                    if (e.cap > 1e-12) {
                        double rc = e.cost + pi[u] - pi[e.to];
                        if (rc < 0.0) rc = 0.0;
                        double nd = dist[u] + rc;
                        if (nd + 1e-12 < dist[e.to]) {
                            dist[e.to] = nd;
                            prev_v[e.to] = u;
                            prev_e[e.to] = ei;
                        }
                    }
                }
            }
            if (dist[t] >= INF_D * 0.5) break;
            for (int i = 0; i < n; ++i) if (dist[i] < INF_D * 0.5) pi[i] += dist[i];
            double push = INF_D;
            for (int v = t; v != s; v = prev_v[v]) {
                double c = adj_d[prev_v[v]][prev_e[v]].cap;
                if (c < push) push = c;
            }
            for (int v = t; v != s; v = prev_v[v]) {
                EdgeD &e = adj_d[prev_v[v]][prev_e[v]];
                e.cap -= push;
                adj_d[v][e.rev].cap += push;
            }
        }
    }

    PyObject *zero = PyFloat_FromDouble(0.0);
    PyObject *res = PyList_New(n);
    for (int i = 0; i < n; ++i) {
        PyObject *row = PyList_New(n);
        for (int j = 0; j < n; ++j) {
            Py_INCREF(zero);
            PyList_SET_ITEM(row, j, zero);
        }
        for (const auto &e : adj_d[i]) {
            if (e.orig_u == i) {
                double flow = e.orig_cap - e.cap;
                if (flow > 1e-12) {
                    Py_DECREF(zero);
                    PyList_SET_ITEM(row, e.to, PyFloat_FromDouble(flow));
                }
            }
        }
        PyList_SET_ITEM(res, i, row);
    }
    Py_DECREF(zero);
    return res;
}

static PyMethodDef Methods[] = {
    {"solve_mcmf", fast_mcmf, METH_VARARGS, "Fast C++ SSP Dijkstra max-flow min-cost"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_fast_mcmf", NULL, -1, Methods
};

PyMODINIT_FUNC PyInit__fast_mcmf(void) {
    return PyModule_Create(&moduledef);
}
