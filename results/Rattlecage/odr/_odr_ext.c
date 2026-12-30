#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <stdlib.h>
#include <string.h>

static PyArrayObject *g_out_arr = NULL;
static Py_ssize_t g_out_n = 0;

static PyObject *unpack_1d_f64(PyObject *obj) {
    if (PyList_CheckExact(obj)) {
        Py_ssize_t n = PyList_GET_SIZE(obj);
        npy_intp dims[1] = {n};
        PyObject *arr = PyArray_SimpleNew(1, dims, NPY_DOUBLE);
        if (!arr) return NULL;
        double *dst = (double *)PyArray_DATA((PyArrayObject *)arr);
        PyObject **it = ((PyListObject *)obj)->ob_item;
        for (Py_ssize_t i = 0; i < n; i++) {
            PyObject *v = it[i];
            if (PyFloat_CheckExact(v)) {
                dst[i] = PyFloat_AS_DOUBLE(v);
            } else {
                double val = PyFloat_AsDouble(v);
                if (val == -1.0 && PyErr_Occurred()) {
                    Py_DECREF(arr);
                    return NULL;
                }
                dst[i] = val;
            }
        }
        return arr;
    }
    return PyArray_FROM_OTF(obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
}

static PyObject *unpack_4_lists(PyObject *self, PyObject *args) {
    PyObject *xo, *yo, *sxo, *syo;
    if (!PyArg_ParseTuple(args, "OOOO", &xo, &yo, &sxo, &syo)) return NULL;
    PyObject *xa = unpack_1d_f64(xo);
    if (!xa) return NULL;
    PyObject *ya = unpack_1d_f64(yo);
    if (!ya) { Py_DECREF(xa); return NULL; }
    PyObject *sxa = unpack_1d_f64(sxo);
    if (!sxa) { Py_DECREF(xa); Py_DECREF(ya); return NULL; }
    PyObject *sya = unpack_1d_f64(syo);
    if (!sya) { Py_DECREF(xa); Py_DECREF(ya); Py_DECREF(sxa); return NULL; }
    PyObject *tup = PyTuple_New(4);
    if (!tup) { Py_DECREF(xa); Py_DECREF(ya); Py_DECREF(sxa); Py_DECREF(sya); return NULL; }
    PyTuple_SET_ITEM(tup, 0, xa);
    PyTuple_SET_ITEM(tup, 1, ya);
    PyTuple_SET_ITEM(tup, 2, sxa);
    PyTuple_SET_ITEM(tup, 3, sya);
    return tup;
}

/* Bit-exact linear model f(B, x) = (B[0] * x) + B[1] with reusable output buffer (compiled with -ffp-contract=off) */
static PyObject *linear_fcn(PyObject *self, PyObject *args) {
    PyObject *B_obj, *x_obj;
    if (!PyArg_ParseTuple(args, "OO", &B_obj, &x_obj)) return NULL;

    PyArrayObject *B_arr = (PyArrayObject *)B_obj;
    PyArrayObject *x_arr = (PyArrayObject *)x_obj;
    const double *B = (const double *)PyArray_DATA(B_arr);
    double b0 = B[0];
    double b1 = B[1];
    Py_ssize_t n = PyArray_SIZE(x_arr);
    const double *x = (const double *)PyArray_DATA(x_arr);

    if (!g_out_arr || g_out_n != n) {
        Py_XDECREF(g_out_arr);
        npy_intp dims[1] = {n};
        g_out_arr = (PyArrayObject *)PyArray_SimpleNew(1, dims, NPY_DOUBLE);
        if (!g_out_arr) { g_out_n = 0; return NULL; }
        g_out_n = n;
    }

    double *out = (double *)PyArray_DATA(g_out_arr);
    for (Py_ssize_t i = 0; i < n; i++) {
        double prod = b0 * x[i];
        out[i] = prod + b1;
    }

    Py_INCREF(g_out_arr);
    return (PyObject *)g_out_arr;
}

static PyMethodDef methods[] = {
    {"unpack_4_lists", unpack_4_lists, METH_VARARGS, "Fast unpack 4 float lists to ndarray"},
    {"linear_fcn", linear_fcn, METH_VARARGS, "Bit-exact zero-alloc linear model for ODRPACK"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_odr_ext",
    NULL,
    -1,
    methods
};

PyMODINIT_FUNC PyInit__odr_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
