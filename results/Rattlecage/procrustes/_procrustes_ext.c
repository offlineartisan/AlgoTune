#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <immintrin.h>
#include <stdlib.h>
#include <math.h>

/* Fast 2D Python list[list[float]] -> contiguous C float64 ndarray with pointer prefetch */
static PyObject *unpack_2d_f64(PyObject *self, PyObject *args) {
    PyObject *obj;
    if (!PyArg_ParseTuple(args, "O", &obj)) return NULL;

    if (PyArray_Check(obj)) {
        return PyArray_FROM_OTF(obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    }
    if (!PyList_CheckExact(obj)) {
        return PyArray_FROM_OTF(obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    }

    Py_ssize_t rows = PyList_GET_SIZE(obj);
    if (rows == 0) {
        npy_intp dims[2] = {0, 0};
        return PyArray_SimpleNew(2, dims, NPY_DOUBLE);
    }
    PyObject *r0 = PyList_GET_ITEM(obj, 0);
    if (!PyList_CheckExact(r0)) {
        return PyArray_FROM_OTF(obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    }
    Py_ssize_t cols = PyList_GET_SIZE(r0);
    npy_intp dims[2] = {rows, cols};
    PyObject *arr = PyArray_SimpleNew(2, dims, NPY_DOUBLE);
    if (!arr) return NULL;
    double *dst = (double *)PyArray_DATA((PyArrayObject *)arr);
    PyObject **row_objs = ((PyListObject *)obj)->ob_item;

    for (Py_ssize_t i = 0; i < rows; i++) {
        PyObject *r = row_objs[i];
        if (!PyList_CheckExact(r) || PyList_GET_SIZE(r) != cols) {
            Py_DECREF(arr);
            return PyArray_FROM_OTF(obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
        }
        PyObject **it = ((PyListObject *)r)->ob_item;
        double *d = dst + i * cols;
        Py_ssize_t j = 0;
        for (; j + 16 < cols; j++) {
            __builtin_prefetch(it[j + 16], 0, 0);
            PyObject *v = it[j];
            d[j] = PyFloat_CheckExact(v) ? PyFloat_AS_DOUBLE(v) : PyFloat_AsDouble(v);
        }
        for (; j < cols; j++) {
            PyObject *v = it[j];
            d[j] = PyFloat_CheckExact(v) ? PyFloat_AS_DOUBLE(v) : PyFloat_AsDouble(v);
        }
        if (PyErr_Occurred()) {
            Py_DECREF(arr);
            return NULL;
        }
    }
    return arr;
}

/* Scale each column j of F-contiguous (n x n) matrix V in-place by w[j]^(-0.25) */
static PyObject *scale_cols_inv_sqrt4(PyObject *self, PyObject *args) {
    PyArrayObject *V_arr, *w_arr;
    if (!PyArg_ParseTuple(args, "O!O!", &PyArray_Type, &V_arr, &PyArray_Type, &w_arr)) {
        return NULL;
    }
    Py_ssize_t n = PyArray_DIM(V_arr, 0);
    double *V = (double *)PyArray_DATA(V_arr);
    const double *w = (const double *)PyArray_DATA(w_arr);

    for (Py_ssize_t j = 0; j < n; j++) {
        double s = 1.0 / sqrt(sqrt(w[j]));
        double *col = V + j * n;
        Py_ssize_t i = 0;
#ifdef __AVX512F__
        __m512d vs = _mm512_set1_pd(s);
        for (; i + 8 <= n; i += 8) {
            _mm512_storeu_pd(col + i, _mm512_mul_pd(_mm512_loadu_pd(col + i), vs));
        }
#endif
        for (; i < n; i++) col[i] *= s;
    }
    Py_RETURN_NONE;
}

/* Mirror lower triangle of F-contiguous symmetric (n x n) matrix S into upper triangle in-place */
static PyObject *mirror_lower_f(PyObject *self, PyObject *args) {
    PyArrayObject *S_arr;
    if (!PyArg_ParseTuple(args, "O!", &PyArray_Type, &S_arr)) return NULL;
    Py_ssize_t n = PyArray_DIM(S_arr, 0);
    double *S = (double *)PyArray_DATA(S_arr);
    /* In F-order: element (i, j) is S[j*n + i]. Lower triangle has i > j. */
    for (Py_ssize_t j = 0; j < n; j++) {
        const double *col_j = S + j * n;
        for (Py_ssize_t i = j + 1; i < n; i++) {
            S[i * n + j] = col_j[i];
        }
    }
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"unpack_2d_f64", unpack_2d_f64, METH_VARARGS, "Fast 2D list to float64 ndarray"},
    {"scale_cols_inv_sqrt4", scale_cols_inv_sqrt4, METH_VARARGS, "In-place column scale by w^(-1/4)"},
    {"mirror_lower_f", mirror_lower_f, METH_VARARGS, "Mirror lower triangle to upper in F-order"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_procrustes_ext",
    NULL,
    -1,
    methods
};

PyMODINIT_FUNC PyInit__procrustes_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
