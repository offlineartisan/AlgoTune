#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int32_t *u_buf;
    int32_t *v_buf;
    Py_ssize_t edge_cap;

    int32_t *head;
    int32_t *cur;
    int32_t *adj;
    Py_ssize_t adj_cap;

    int32_t *disc;
    int32_t *low;
    int32_t *parent;
    int32_t *root_children;
    int32_t *stack_node;
    int32_t *stack_edge;
    uint8_t *is_ap;
    Py_ssize_t node_cap;
} APWorkspace;

static APWorkspace g_ws = {0};

static int ensure_node_cap(Py_ssize_t n) {
    if (n <= g_ws.node_cap) return 0;
    Py_ssize_t cap = g_ws.node_cap ? g_ws.node_cap : 1024;
    while (cap < n) cap *= 2;
    int32_t *p1 = (int32_t *)realloc(g_ws.head, (size_t)(cap + 1) * sizeof(int32_t));
    int32_t *p2 = (int32_t *)realloc(g_ws.cur, (size_t)cap * sizeof(int32_t));
    int32_t *p3 = (int32_t *)realloc(g_ws.disc, (size_t)cap * sizeof(int32_t));
    int32_t *p4 = (int32_t *)realloc(g_ws.low, (size_t)cap * sizeof(int32_t));
    int32_t *p5 = (int32_t *)realloc(g_ws.parent, (size_t)cap * sizeof(int32_t));
    int32_t *p6 = (int32_t *)realloc(g_ws.root_children, (size_t)cap * sizeof(int32_t));
    int32_t *p7 = (int32_t *)realloc(g_ws.stack_node, (size_t)cap * sizeof(int32_t));
    int32_t *p8 = (int32_t *)realloc(g_ws.stack_edge, (size_t)cap * sizeof(int32_t));
    uint8_t *p9 = (uint8_t *)realloc(g_ws.is_ap, (size_t)cap * sizeof(uint8_t));
    if (p1) g_ws.head = p1;
    if (p2) g_ws.cur = p2;
    if (p3) g_ws.disc = p3;
    if (p4) g_ws.low = p4;
    if (p5) g_ws.parent = p5;
    if (p6) g_ws.root_children = p6;
    if (p7) g_ws.stack_node = p7;
    if (p8) g_ws.stack_edge = p8;
    if (p9) g_ws.is_ap = p9;
    if (!p1 || !p2 || !p3 || !p4 || !p5 || !p6 || !p7 || !p8 || !p9) {
        PyErr_NoMemory();
        return -1;
    }
    g_ws.node_cap = cap;
    return 0;
}

static int ensure_edge_cap(Py_ssize_t m) {
    if (m <= g_ws.edge_cap && 2 * m <= g_ws.adj_cap) return 0;
    Py_ssize_t ecap = g_ws.edge_cap ? g_ws.edge_cap : 4096;
    while (ecap < m) ecap *= 2;
    int32_t *p1 = (int32_t *)realloc(g_ws.u_buf, (size_t)ecap * sizeof(int32_t));
    int32_t *p2 = (int32_t *)realloc(g_ws.v_buf, (size_t)ecap * sizeof(int32_t));
    int32_t *p3 = (int32_t *)realloc(g_ws.adj, (size_t)(2 * ecap) * sizeof(int32_t));
    if (p1) g_ws.u_buf = p1;
    if (p2) g_ws.v_buf = p2;
    if (p3) g_ws.adj = p3;
    if (!p1 || !p2 || !p3) {
        PyErr_NoMemory();
        return -1;
    }
    g_ws.edge_cap = ecap;
    g_ws.adj_cap = 2 * ecap;
    return 0;
}

static PyObject *find_articulation_points(PyObject *self, PyObject *args) {
    Py_ssize_t num_nodes;
    PyObject *edges_obj;
    if (!PyArg_ParseTuple(args, "nO", &num_nodes, &edges_obj)) {
        return NULL;
    }
    if (num_nodes <= 2) {
        return PyList_New(0);
    }

    PyObject *edges_seq = NULL;
    PyObject **items = NULL;
    Py_ssize_t raw_m = 0;

    if (PyList_CheckExact(edges_obj)) {
        raw_m = PyList_GET_SIZE(edges_obj);
        items = ((PyListObject *)edges_obj)->ob_item;
    } else if (PyTuple_CheckExact(edges_obj)) {
        raw_m = PyTuple_GET_SIZE(edges_obj);
        items = ((PyTupleObject *)edges_obj)->ob_item;
    } else {
        edges_seq = PySequence_Fast(edges_obj, "edges must be a sequence");
        if (!edges_seq) return NULL;
        raw_m = PySequence_Fast_GET_SIZE(edges_seq);
        items = PySequence_Fast_ITEMS(edges_seq);
    }

    if (raw_m == 0) {
        Py_XDECREF(edges_seq);
        return PyList_New(0);
    }

    if (ensure_node_cap(num_nodes) < 0 || ensure_edge_cap(raw_m) < 0) {
        Py_XDECREF(edges_seq);
        return NULL;
    }

    int32_t *head = g_ws.head;
    int32_t *u_buf = g_ws.u_buf;
    int32_t *v_buf = g_ws.v_buf;
    memset(head, 0, (size_t)(num_nodes + 1) * sizeof(int32_t));

    Py_ssize_t valid_m = 0;
    for (Py_ssize_t i = 0; i < raw_m; ++i) {
        PyObject *e = items[i];
        PyObject *ou, *ov;
        if (PyList_CheckExact(e) && PyList_GET_SIZE(e) == 2) {
            ou = PyList_GET_ITEM(e, 0);
            ov = PyList_GET_ITEM(e, 1);
        } else if (PyTuple_CheckExact(e) && PyTuple_GET_SIZE(e) == 2) {
            ou = PyTuple_GET_ITEM(e, 0);
            ov = PyTuple_GET_ITEM(e, 1);
        } else {
            PyObject *es = PySequence_Fast(e, "edge must be a 2-sequence");
            if (!es || PySequence_Fast_GET_SIZE(es) != 2) {
                Py_XDECREF(es);
                Py_XDECREF(edges_seq);
                if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "edge must have length 2");
                return NULL;
            }
            long lu = PyLong_AsLong(PySequence_Fast_GET_ITEM(es, 0));
            long lv = PyLong_AsLong(PySequence_Fast_GET_ITEM(es, 1));
            Py_DECREF(es);
            if ((lu == -1 || lv == -1) && PyErr_Occurred()) {
                Py_XDECREF(edges_seq);
                return NULL;
            }
            if (lu != lv && lu >= 0 && lu < num_nodes && lv >= 0 && lv < num_nodes) {
                u_buf[valid_m] = (int32_t)lu;
                v_buf[valid_m] = (int32_t)lv;
                head[lu + 1]++;
                head[lv + 1]++;
                valid_m++;
            }
            continue;
        }
        long lu = PyLong_AsLong(ou);
        long lv = PyLong_AsLong(ov);
        if ((lu == -1 || lv == -1) && PyErr_Occurred()) {
            Py_XDECREF(edges_seq);
            return NULL;
        }
        if (lu != lv && lu >= 0 && lu < num_nodes && lv >= 0 && lv < num_nodes) {
            u_buf[valid_m] = (int32_t)lu;
            v_buf[valid_m] = (int32_t)lv;
            head[lu + 1]++;
            head[lv + 1]++;
            valid_m++;
        }
    }
    Py_XDECREF(edges_seq);

    if (valid_m == 0) {
        return PyList_New(0);
    }

    int32_t *cur = g_ws.cur;
    int32_t *adj = g_ws.adj;
    for (Py_ssize_t i = 0; i < num_nodes; ++i) {
        head[i + 1] += head[i];
        cur[i] = head[i];
    }

    for (Py_ssize_t i = 0; i < valid_m; ++i) {
        int32_t u = u_buf[i];
        int32_t v = v_buf[i];
        adj[cur[u]++] = v;
        adj[cur[v]++] = u;
    }

    int32_t *disc = g_ws.disc;
    int32_t *low = g_ws.low;
    int32_t *parent = g_ws.parent;
    int32_t *root_children = g_ws.root_children;
    int32_t *stack_node = g_ws.stack_node;
    int32_t *stack_edge = g_ws.stack_edge;
    uint8_t *is_ap = g_ws.is_ap;

    memset(disc, 0, (size_t)num_nodes * sizeof(int32_t));
    memset(is_ap, 0, (size_t)num_nodes * sizeof(uint8_t));

    int32_t timer = 0;
    for (int32_t start = 0; start < (int32_t)num_nodes; ++start) {
        if (disc[start] != 0 || head[start] == head[start + 1]) continue;

        disc[start] = low[start] = ++timer;
        parent[start] = -1;
        root_children[start] = 0;

        int32_t top = 0;
        stack_node[0] = start;
        stack_edge[0] = head[start];

        while (top >= 0) {
            int32_t u = stack_node[top];
            int32_t ei = stack_edge[top];
            int32_t end = head[u + 1];

            if (ei < end) {
                int32_t v = adj[ei];
                stack_edge[top] = ei + 1;

                if (disc[v] == 0) {
                    parent[v] = u;
                    disc[v] = low[v] = ++timer;
                    if (parent[u] == -1) {
                        root_children[u]++;
                    }
                    top++;
                    stack_node[top] = v;
                    stack_edge[top] = head[v];
                } else if (v != parent[u]) {
                    int32_t dv = disc[v];
                    if (dv < low[u]) low[u] = dv;
                }
            } else {
                top--;
                int32_t p = parent[u];
                if (p != -1) {
                    int32_t lu = low[u];
                    if (lu < low[p]) low[p] = lu;
                    if (parent[p] != -1 && lu >= disc[p]) {
                        is_ap[p] = 1;
                    }
                } else {
                    if (root_children[u] > 1) {
                        is_ap[u] = 1;
                    }
                }
            }
        }
    }

    Py_ssize_t ap_count = 0;
    for (Py_ssize_t i = 0; i < num_nodes; ++i) {
        ap_count += is_ap[i];
    }

    PyObject *res = PyList_New(ap_count);
    if (!res) return NULL;
    Py_ssize_t idx = 0;
    for (Py_ssize_t i = 0; i < num_nodes; ++i) {
        if (is_ap[i]) {
            PyObject *val = PyLong_FromSsize_t(i);
            if (!val) {
                Py_DECREF(res);
                return NULL;
            }
            PyList_SET_ITEM(res, idx++, val);
        }
    }
    return res;
}

static PyMethodDef APMethods[] = {
    {"find_articulation_points", find_articulation_points, METH_VARARGS, "Find articulation points via iterative Tarjan DFS"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef apmodule = {
    PyModuleDef_HEAD_INIT,
    "_ap_ext",
    NULL,
    -1,
    APMethods
};

PyMODINIT_FUNC PyInit__ap_ext(void) {
    return PyModule_Create(&apmodule);
}
