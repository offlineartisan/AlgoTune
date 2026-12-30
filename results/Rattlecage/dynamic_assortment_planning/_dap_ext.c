#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

/* Exact Min-Cost Flow (Successive Shortest Path with Johnson potentials)
 * for Dynamic Assortment Planning:
 * maximize sum_{t,i} w[t][i] * x[t,i]
 * s.t. sum_i x[t,i] <= 1 (for each t in 0..T-1)
 *      sum_t x[t,i] <= cap[i] (for each i in 0..N-1)
 *      x[t,i] in {0, 1}
 */
static PyObject *solve_dap(PyObject *self, PyObject *args) {
    int T, N;
    PyObject *prices_obj, *caps_obj, *probs_obj;
    if (!PyArg_ParseTuple(args, "iiOOO", &T, &N, &prices_obj, &caps_obj, &probs_obj)) {
        return NULL;
    }

    if (T <= 0) {
        return PyList_New(0);
    }
    if (N <= 0) {
        PyObject *out = PyList_New(T);
        for (int t = 0; t < T; t++) PyList_SET_ITEM(out, t, PyLong_FromLong(-1));
        return out;
    }

    double *prices = (double *)malloc((size_t)N * sizeof(double));
    int *caps = (int *)malloc((size_t)N * sizeof(int));
    double *W = (double *)malloc((size_t)(T * N) * sizeof(double));
    if (!prices || !caps || !W) {
        free(prices); free(caps); free(W);
        PyErr_NoMemory();
        return NULL;
    }

    PyObject *p_seq = PySequence_Fast(prices_obj, "prices");
    PyObject *c_seq = PySequence_Fast(caps_obj, "capacities");
    PyObject *pr_seq = PySequence_Fast(probs_obj, "probs");
    if (!p_seq || !c_seq || !pr_seq) {
        Py_XDECREF(p_seq); Py_XDECREF(c_seq); Py_XDECREF(pr_seq);
        free(prices); free(caps); free(W);
        return NULL;
    }

    PyObject **p_items = PySequence_Fast_ITEMS(p_seq);
    PyObject **c_items = PySequence_Fast_ITEMS(c_seq);
    PyObject **pr_rows = PySequence_Fast_ITEMS(pr_seq);

    for (int i = 0; i < N; i++) {
        prices[i] = PyFloat_AsDouble(p_items[i]);
        caps[i] = (int)PyLong_AsLong(c_items[i]);
        if (caps[i] < 0) caps[i] = 0;
        if (caps[i] > T) caps[i] = T;
    }

    for (int t = 0; t < T; t++) {
        PyObject *row = PySequence_Fast(pr_rows[t], "probs row");
        if (!row) {
            Py_DECREF(p_seq); Py_DECREF(c_seq); Py_DECREF(pr_seq);
            free(prices); free(caps); free(W);
            return NULL;
        }
        PyObject **ritems = PySequence_Fast_ITEMS(row);
        double *Wt = W + t * N;
        for (int i = 0; i < N; i++) {
            double pr = PyFloat_CheckExact(ritems[i]) ? PyFloat_AS_DOUBLE(ritems[i]) : PyFloat_AsDouble(ritems[i]);
            Wt[i] = prices[i] * pr;
        }
        Py_DECREF(row);
    }
    Py_DECREF(p_seq); Py_DECREF(c_seq); Py_DECREF(pr_seq);
    if (PyErr_Occurred()) {
        free(prices); free(caps); free(W);
        return NULL;
    }

    /* Nodes:
     * 0 .. T-1        : period nodes L_t
     * T .. T+N-1      : product nodes R_i
     * sink = T + N
     * (Source S is implicit: all unmatched L_t start at dist 0!)
     */
    int V = T + N + 1;
    int sink = T + N;

    int *match = (int *)malloc((size_t)T * sizeof(int));
    int *used = (int *)calloc((size_t)N, sizeof(int));
    double *pi = (double *)calloc((size_t)V, sizeof(double));
    double *dist = (double *)malloc((size_t)V * sizeof(double));
    int *parent = (int *)malloc((size_t)V * sizeof(int));
    unsigned char *vis = (unsigned char *)malloc((size_t)V);

    if (!match || !used || !pi || !dist || !parent || !vis) {
        free(prices); free(caps); free(W);
        free(match); free(used); free(pi); free(dist); free(parent); free(vis);
        PyErr_NoMemory();
        return NULL;
    }

    for (int t = 0; t < T; t++) match[t] = -1;

    /* Initialize Johnson potentials so all initial forward edges have reduced cost >= 0:
     * pi[L_t] = 0
     * pi[R_i] = min(0, min_t(-W[t, i]))
     * pi[sink] = min_i pi[R_i] */
    double min_pi_r = 0.0;
    for (int i = 0; i < N; i++) {
        double m = 0.0;
        for (int t = 0; t < T; t++) {
            double c = -W[t * N + i];
            if (c < m) m = c;
        }
        pi[T + i] = m;
        if (m < min_pi_r) min_pi_r = m;
    }
    pi[sink] = min_pi_r;

    const double INF = 1e300;
    for (int step = 0; step < T; step++) {
        for (int v = 0; v < V; v++) {
            dist[v] = INF;
            parent[v] = -1;
            vis[v] = 0;
        }
        /* Source edges: S -> L_t for all unmatched t, cost 0, rc = 0 - pi[L_t] */
        for (int t = 0; t < T; t++) {
            if (match[t] == -1) {
                double d = -pi[t];
                if (d < 0.0) d = 0.0;
                dist[t] = d;
            }
        }

        /* O(V^2) Dijkstra */
        for (int iter = 0; iter < V; iter++) {
            int u = -1;
            double best = INF;
            for (int v = 0; v < V; v++) {
                if (!vis[v] && dist[v] < best) {
                    best = dist[v];
                    u = v;
                }
            }
            if (u == -1) break;
            vis[u] = 1;

            if (u < T) {
                /* Period node L_u: forward edges to all R_i with i != match[u] and W[u,i] > 0 */
                int mu = match[u];
                const double *Wu = W + u * N;
                double base = dist[u] + pi[u];
                for (int i = 0; i < N; i++) {
                    if (i == mu) continue;
                    double w = Wu[i];
                    if (w <= 0.0) continue;
                    int v = T + i;
                    if (vis[v]) continue;
                    double rc = -w + pi[u] - pi[v];
                    if (rc < 0.0) rc = 0.0;
                    double nd = dist[u] + rc;
                    if (nd < dist[v]) {
                        dist[v] = nd;
                        parent[v] = u;
                    }
                }
                (void)base;
            } else if (u < T + N) {
                /* Product node R_i */
                int i = u - T;
                /* Forward edge to sink if used[i] < caps[i] */
                if (used[i] < caps[i] && !vis[sink]) {
                    double rc = 0.0 + pi[u] - pi[sink];
                    if (rc < 0.0) rc = 0.0;
                    double nd = dist[u] + rc;
                    if (nd < dist[sink]) {
                        dist[sink] = nd;
                        parent[sink] = u;
                    }
                }
                /* Backward edges to matched periods t with match[t] == i (cost +W[t, i]) */
                for (int t = 0; t < T; t++) {
                    if (match[t] == i && !vis[t]) {
                        double rc = W[t * N + i] + pi[u] - pi[t];
                        if (rc < 0.0) rc = 0.0;
                        double nd = dist[u] + rc;
                        if (nd < dist[t]) {
                            dist[t] = nd;
                            parent[t] = u;
                        }
                    }
                }
            }
        }

        if (dist[sink] >= INF * 0.5) break;

        /* Update potentials for all reached vertices */
        for (int v = 0; v < V; v++) {
            if (dist[v] < INF * 0.5) {
                pi[v] += dist[v];
            }
        }

        /* Actual path cost is pi[sink]. Stop if non-negative (no profit gain). */
        if (pi[sink] >= -1e-12) break;

        /* Augment along path sink <- R_i <- L_t <- ... */
        int cur = parent[sink];
        used[cur - T]++;
        while (cur != -1) {
            int p = parent[cur];
            if (cur >= T && p >= 0 && p < T) {
                /* Forward edge L_p -> R_{cur - T} */
                match[p] = cur - T;
            }
            cur = p;
        }
    }

    PyObject *out = PyList_New(T);
    if (out) {
        for (int t = 0; t < T; t++) {
            PyList_SET_ITEM(out, t, PyLong_FromLong(match[t]));
        }
    }

    free(prices); free(caps); free(W);
    free(match); free(used); free(pi); free(dist); free(parent); free(vis);
    return out;
}

static PyMethodDef methods[] = {
    {"solve_dap", solve_dap, METH_VARARGS, "Fast exact Min-Cost Flow for DAP"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_dap_ext",
    NULL,
    -1,
    methods
};

PyMODINIT_FUNC PyInit__dap_ext(void) {
    return PyModule_Create(&moduledef);
}
