#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct {
    int32_t *row_ptr;
    int32_t *dangling;
    int32_t *seen;
    double *inv_deg;
    double *x;
    double *x_new;
    Py_ssize_t n_cap;

    int32_t *col_idx;
    Py_ssize_t m_cap;
} PRWorkspace;

static PRWorkspace g_ws = {0};

static int ensure_n(Py_ssize_t n) {
    if (n <= g_ws.n_cap) return 0;
    Py_ssize_t cap = g_ws.n_cap ? g_ws.n_cap : 8192;
    while (cap < n) cap *= 2;
    int32_t *p1 = (int32_t *)realloc(g_ws.row_ptr, (size_t)(cap + 1) * sizeof(int32_t));
    int32_t *p2 = (int32_t *)realloc(g_ws.dangling, (size_t)cap * sizeof(int32_t));
    int32_t *p3 = (int32_t *)realloc(g_ws.seen, (size_t)cap * sizeof(int32_t));
    double *p4 = (double *)realloc(g_ws.inv_deg, (size_t)cap * sizeof(double));
    double *p5 = (double *)realloc(g_ws.x, (size_t)cap * sizeof(double));
    double *p6 = (double *)realloc(g_ws.x_new, (size_t)cap * sizeof(double));
    if (p1) g_ws.row_ptr = p1;
    if (p2) g_ws.dangling = p2;
    if (p3) g_ws.seen = p3;
    if (p4) g_ws.inv_deg = p4;
    if (p5) g_ws.x = p5;
    if (p6) g_ws.x_new = p6;
    if (!p1 || !p2 || !p3 || !p4 || !p5 || !p6) {
        PyErr_NoMemory();
        return -1;
    }
    g_ws.n_cap = cap;
    return 0;
}

static int ensure_m(Py_ssize_t m) {
    if (m <= g_ws.m_cap) return 0;
    Py_ssize_t cap = g_ws.m_cap ? g_ws.m_cap : 65536;
    while (cap < m) cap *= 2;
    int32_t *p = (int32_t *)realloc(g_ws.col_idx, (size_t)cap * sizeof(int32_t));
    if (!p) {
        PyErr_NoMemory();
        return -1;
    }
    g_ws.col_idx = p;
    g_ws.m_cap = cap;
    return 0;
}

static PyObject *compute_pagerank(PyObject *self, PyObject *args) {
    PyObject *adj_obj;
    double alpha = 0.85;
    int max_iter = 100;
    double tol = 1e-6;
    if (!PyArg_ParseTuple(args, "O|did", &adj_obj, &alpha, &max_iter, &tol)) {
        return NULL;
    }

    PyObject *adj_seq = NULL;
    PyObject **rows = NULL;
    Py_ssize_t n = 0;

    if (PyList_CheckExact(adj_obj)) {
        n = PyList_GET_SIZE(adj_obj);
        rows = ((PyListObject *)adj_obj)->ob_item;
    } else {
        adj_seq = PySequence_Fast(adj_obj, "adjacency_list must be a sequence");
        if (!adj_seq) return NULL;
        n = PySequence_Fast_GET_SIZE(adj_seq);
        rows = PySequence_Fast_ITEMS(adj_seq);
    }

    if (n == 0) {
        Py_XDECREF(adj_seq);
        return PyList_New(0);
    }
    if (n == 1) {
        Py_XDECREF(adj_seq);
        PyObject *res = PyList_New(1);
        if (!res) return NULL;
        PyList_SET_ITEM(res, 0, PyFloat_FromDouble(1.0));
        return res;
    }

    if (ensure_n(n) < 0) {
        Py_XDECREF(adj_seq);
        return NULL;
    }

    // Count total edges first to size col_idx once
    Py_ssize_t total_m = 0;
    for (Py_ssize_t u = 0; u < n; ++u) {
        PyObject *row = rows[u];
        if (PyList_CheckExact(row)) {
            total_m += PyList_GET_SIZE(row);
        } else {
            total_m += PySequence_Size(row);
        }
    }

    if (ensure_m(total_m > 0 ? total_m : 1) < 0) {
        Py_XDECREF(adj_seq);
        return NULL;
    }

    int32_t *row_ptr = g_ws.row_ptr;
    int32_t *col_idx = g_ws.col_idx;
    int32_t *dangling = g_ws.dangling;
    int32_t *seen = g_ws.seen;
    double *inv_deg = g_ws.inv_deg;
    int seen_initialized = 0;

    Py_ssize_t pos = 0;
    Py_ssize_t n_dang = 0;
    row_ptr[0] = 0;

    for (Py_ssize_t u = 0; u < n; ++u) {
        PyObject *row = rows[u];
        PyObject *row_seq = NULL;
        PyObject **ritems = NULL;
        Py_ssize_t deg = 0;

        if (PyList_CheckExact(row)) {
            deg = PyList_GET_SIZE(row);
            ritems = ((PyListObject *)row)->ob_item;
        } else {
            row_seq = PySequence_Fast(row, "row must be a sequence");
            if (!row_seq) { Py_XDECREF(adj_seq); return NULL; }
            deg = PySequence_Fast_GET_SIZE(row_seq);
            ritems = PySequence_Fast_ITEMS(row_seq);
        }

        Py_ssize_t start = pos;
        int32_t prev_v = -1;
        int sorted_unique = 1;

        for (Py_ssize_t k = 0; k < deg; ++k) {
            long lv = PyLong_AsLong(ritems[k]);
            if (lv == -1 && PyErr_Occurred()) {
                Py_XDECREF(row_seq);
                Py_XDECREF(adj_seq);
                return NULL;
            }
            if (lv >= 0 && lv < n) {
                int32_t v = (int32_t)lv;
                if (v <= prev_v) sorted_unique = 0;
                prev_v = v;
                col_idx[pos++] = v;
            }
        }
        Py_XDECREF(row_seq);

        if (!sorted_unique) {
            if (!seen_initialized) {
                memset(seen, -1, (size_t)n * sizeof(int32_t));
                seen_initialized = 1;
            }
            Py_ssize_t wpos = start;
            for (Py_ssize_t k = start; k < pos; ++k) {
                int32_t v = col_idx[k];
                if (seen[v] != (int32_t)u) {
                    seen[v] = (int32_t)u;
                    col_idx[wpos++] = v;
                }
            }
            pos = wpos;
        }

        row_ptr[u + 1] = (int32_t)pos;
        Py_ssize_t out_deg = pos - start;
        if (out_deg > 0) {
            inv_deg[u] = alpha / (double)out_deg;
        } else {
            inv_deg[u] = 0.0;
            dangling[n_dang++] = (int32_t)u;
        }
    }
    Py_XDECREF(adj_seq);

    double *x = g_ws.x;
    double *x_new = g_ws.x_new;
    const double inv_n = 1.0 / (double)n;
    const double one_minus_alpha = 1.0 - alpha;
    const double stop_tol = (double)n * tol;

    for (Py_ssize_t i = 0; i < n; ++i) {
        x[i] = inv_n;
    }

    int converged = 0;
    for (int iter = 0; iter < max_iter; ++iter) {
        double dsum = 0.0;
        for (Py_ssize_t k = 0; k < n_dang; ++k) {
            dsum += x[dangling[k]];
        }
        const double base = (one_minus_alpha + alpha * dsum) * inv_n;
        for (Py_ssize_t i = 0; i < n; ++i) {
            x_new[i] = base;
        }
        for (Py_ssize_t u = 0; u < n; ++u) {
            int32_t s = row_ptr[u];
            int32_t e = row_ptr[u + 1];
            if (s < e) {
                const double contrib = x[u] * inv_deg[u];
                for (int32_t k = s; k < e; ++k) {
                    x_new[col_idx[k]] += contrib;
                }
            }
        }
        double err = 0.0;
        for (Py_ssize_t i = 0; i < n; ++i) {
            err += fabs(x_new[i] - x[i]);
        }
        double *tmp = x;
        x = x_new;
        x_new = tmp;

        if (err < stop_tol) {
            converged = 1;
            break;
        }
    }

    PyObject *res = PyList_New(n);
    if (!res) return NULL;
    if (!converged) {
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyList_SET_ITEM(res, i, PyFloat_FromDouble(0.0));
        }
    } else {
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyList_SET_ITEM(res, i, PyFloat_FromDouble(x[i]));
        }
    }
    return res;
}

static PyMethodDef PRMethods[] = {
    {"compute_pagerank", compute_pagerank, METH_VARARGS, "Fast CSR push-based PageRank"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef prmodule = {
    PyModuleDef_HEAD_INIT,
    "_pr_ext",
    NULL,
    -1,
    PRMethods
};

PyMODINIT_FUNC PyInit__pr_ext(void) {
    return PyModule_Create(&prmodule);
}
