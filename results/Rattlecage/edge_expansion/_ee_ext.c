#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static PyObject *k_adj, *k_nodes_S, *k_out;

static PyObject *make_result(double val) {
    PyObject *res = PyDict_New();
    PyObject *v = PyFloat_FromDouble(val);
    PyDict_SetItem(res, k_out, v);
    Py_DECREF(v);
    return res;
}

static PyObject *solve_ee(PyObject *self, PyObject *problem) {
    PyObject *adj = PyDict_GetItem(problem, k_adj);
    PyObject *nodes_S = PyDict_GetItem(problem, k_nodes_S);
    if (!adj || !nodes_S) {
        PyErr_SetString(PyExc_KeyError, "Missing adjacency_list or nodes_S");
        return NULL;
    }

    Py_ssize_t n = PyList_CheckExact(adj) ? PyList_GET_SIZE(adj) : PySequence_Size(adj);
    if (n <= 1) return make_result(0.0);

    Py_ssize_t s_raw_len = PyList_CheckExact(nodes_S) ? PyList_GET_SIZE(nodes_S) : PySequence_Size(nodes_S);
    if (s_raw_len == 0) return make_result(0.0);

    uint8_t stack_inS[16384];
    uint8_t *in_S = (n <= 16384) ? stack_inS : (uint8_t *)malloc((size_t)n);
    if (!in_S) return PyErr_NoMemory();
    memset(in_S, 0, (size_t)n);

    Py_ssize_t s_cnt = 0;
    if (PyList_CheckExact(nodes_S)) {
        for (Py_ssize_t i = 0; i < s_raw_len; i++) {
            long u = PyLong_AsLong(PyList_GET_ITEM(nodes_S, i));
            if (u >= 0 && u < n && !in_S[u]) {
                in_S[u] = 1;
                s_cnt++;
            }
        }
    } else {
        PyObject *it = PyObject_GetIter(nodes_S);
        PyObject *item;
        while ((item = PyIter_Next(it)) != NULL) {
            long u = PyLong_AsLong(item);
            Py_DECREF(item);
            if (u >= 0 && u < n && !in_S[u]) {
                in_S[u] = 1;
                s_cnt++;
            }
        }
        Py_DECREF(it);
    }

    if (s_cnt == 0 || s_cnt == n) {
        if (in_S != stack_inS) free(in_S);
        return make_result(0.0);
    }

    /* Count directed cut edges: both S -> T and T -> S (matches nx.cut_size on DiGraph).
     * Deduplicate parallel edges on the fly: fast path assumes sorted neighbors;
     * fallback stamp array only allocated if an unsorted row is encountered. */
    int32_t *seen = NULL;
    long long cut = 0;

    for (Py_ssize_t u = 0; u < n; u++) {
        PyObject *nbrs = PyList_GET_ITEM(adj, u);
        Py_ssize_t deg = PyList_GET_SIZE(nbrs);
        if (deg == 0) continue;

        uint8_t u_in = in_S[u];
        long prev = -1;
        int unsorted = 0;
        long long row_cut = 0;

        for (Py_ssize_t j = 0; j < deg; j++) {
            long v = PyLong_AsLong(PyList_GET_ITEM(nbrs, j));
            if (v > prev) {
                prev = v;
                if (v >= 0 && v < n && in_S[v] != u_in) row_cut++;
            } else if (v == prev) {
                continue; /* duplicate in sorted list */
            } else {
                unsorted = 1;
                break;
            }
        }

        if (!unsorted) {
            cut += row_cut;
        } else {
            if (!seen) {
                seen = (int32_t *)malloc((size_t)n * sizeof(int32_t));
                if (!seen) {
                    if (in_S != stack_inS) free(in_S);
                    return PyErr_NoMemory();
                }
                memset(seen, -1, (size_t)n * sizeof(int32_t));
            }
            int32_t stamp = (int32_t)u;
            for (Py_ssize_t j = 0; j < deg; j++) {
                long v = PyLong_AsLong(PyList_GET_ITEM(nbrs, j));
                if (v >= 0 && v < n && seen[v] != stamp) {
                    seen[v] = stamp;
                    if (in_S[v] != u_in) cut++;
                }
            }
        }
    }

    if (seen) free(seen);
    if (in_S != stack_inS) free(in_S);

    Py_ssize_t denom = (s_cnt < n - s_cnt) ? s_cnt : (n - s_cnt);
    return make_result((double)cut / (double)denom);
}

static PyMethodDef methods[] = {
    {"solve", solve_ee, METH_O, "Compute directed edge expansion matching NetworkX"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_ee_ext", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__ee_ext(void) {
    PyObject *m = PyModule_Create(&moduledef);
    if (!m) return NULL;
    k_adj = PyUnicode_InternFromString("adjacency_list");
    k_nodes_S = PyUnicode_InternFromString("nodes_S");
    k_out = PyUnicode_InternFromString("edge_expansion");
    return m;
}
