#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <math.h>
#include <stdlib.h>

/*
 * Fast zero-allocation C builder for firls Toeplitz+Hankel matrix Q (Fortran order),
 * filling a preallocated caller buffer to avoid 10MB kernel page faults on every call.
 */
static PyObject *fill_Q_f_order(PyObject *self, PyObject *args) {
    PyObject *q_obj, *Q_obj;
    if (!PyArg_ParseTuple(args, "OO", &q_obj, &Q_obj)) return NULL;

    PyArrayObject *q_arr = (PyArrayObject *)PyArray_FROM_OTF(q_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    if (!q_arr) return NULL;
    PyArrayObject *Q_arr = (PyArrayObject *)Q_obj;

    npy_intp numtaps = PyArray_SIZE(q_arr);
    npy_intp M = (numtaps - 1) / 2;
    npy_intp N = M + 1;

    const double * __restrict__ q = (const double *)PyArray_DATA(q_arr);
    double * __restrict__ Q = (double *)PyArray_DATA(Q_arr);

    for (npy_intp j = 0; j < N; j++) {
        double * __restrict__ col = Q + j * N;
        for (npy_intp i = 0; i <= j; i++) {
            col[i] = q[j - i] + q[i + j];
        }
        for (npy_intp i = j + 1; i < N; i++) {
            col[i] = q[i - j] + q[i + j];
        }
    }

    Py_DECREF(q_arr);
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"fill_Q", fill_Q_f_order, METH_VARARGS, "Fill preallocated Fortran-order Toeplitz+Hankel matrix Q"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_firls_ext", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__firls_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
