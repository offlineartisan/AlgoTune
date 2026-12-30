#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cstdint>
#include <vector>

static std::vector<int32_t> g_parent;
static std::vector<uint8_t> g_rank;

static inline int32_t find_root(int32_t* __restrict__ p, int32_t x) {
    while (p[x] != x) {
        int32_t px = p[x];
        p[x] = p[px];
        x = p[x];
    }
    return x;
}

static PyObject* count_cc(PyObject* self, PyObject* args) {
    PyObject* edges_obj;
    Py_ssize_t n;
    if (!PyArg_ParseTuple(args, "On", &edges_obj, &n)) {
        return nullptr;
    }
    if (n <= 0) {
        if (PyList_CheckExact(edges_obj) && PyList_GET_SIZE(edges_obj) == 0) {
            return PyLong_FromLong(0);
        }
        Py_RETURN_NONE;
    }

    if ((size_t)n > g_parent.size()) {
        g_parent.resize(n);
        g_rank.resize(n);
    }
    int32_t* __restrict__ parent = g_parent.data();
    uint8_t* __restrict__ rank = g_rank.data();
    for (int32_t i = 0; i < (int32_t)n; ++i) {
        parent[i] = i;
        rank[i] = 0;
    }

    int32_t cc = (int32_t)n;

    if (PyList_CheckExact(edges_obj)) {
        Py_ssize_t m = PyList_GET_SIZE(edges_obj);
        PyObject** items = ((PyListObject*)edges_obj)->ob_item;
        for (Py_ssize_t i = 0; i < m; ++i) {
            PyObject* edge = items[i];
            PyObject *ou, *ov;
            if (PyTuple_CheckExact(edge)) {
                if (PyTuple_GET_SIZE(edge) != 2) Py_RETURN_NONE;
                ou = PyTuple_GET_ITEM(edge, 0);
                ov = PyTuple_GET_ITEM(edge, 1);
            } else if (PyList_CheckExact(edge)) {
                if (PyList_GET_SIZE(edge) != 2) Py_RETURN_NONE;
                ou = PyList_GET_ITEM(edge, 0);
                ov = PyList_GET_ITEM(edge, 1);
            } else {
                Py_RETURN_NONE;
            }
            long u = PyLong_AsLong(ou);
            long v = PyLong_AsLong(ov);
            if ((unsigned long)u >= (unsigned long)n || (unsigned long)v >= (unsigned long)n) {
                PyErr_Clear();
                Py_RETURN_NONE;
            }
            int32_t ru = find_root(parent, (int32_t)u);
            int32_t rv = find_root(parent, (int32_t)v);
            if (ru != rv) {
                if (rank[ru] < rank[rv]) {
                    parent[ru] = rv;
                } else {
                    parent[rv] = ru;
                    if (rank[ru] == rank[rv]) rank[ru]++;
                }
                --cc;
            }
        }
        return PyLong_FromLong(cc);
    }

    Py_RETURN_NONE;
}

static PyMethodDef Methods[] = {
    {"count_cc", count_cc, METH_VARARGS, "Fast connected components via union-find"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_cc_ext", nullptr, -1, Methods
};

PyMODINIT_FUNC PyInit__cc_ext(void) {
    return PyModule_Create(&moduledef);
}
