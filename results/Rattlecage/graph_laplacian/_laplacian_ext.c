#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

static int unpack_ints32(PyObject *obj, int32_t **out_ptr, int *need_free, Py_ssize_t *out_len) {
    if (PyList_CheckExact(obj)) {
        Py_ssize_t n = PyList_GET_SIZE(obj);
        int32_t *buf = (int32_t *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int32_t));
        if (!buf) { PyErr_NoMemory(); return -1; }
        PyObject **items = ((PyListObject *)obj)->ob_item;
        for (Py_ssize_t i = 0; i < n; i++) {
            long v = PyLong_AsLong(items[i]);
            if (v == -1 && PyErr_Occurred()) { free(buf); return -1; }
            buf[i] = (int32_t)v;
        }
        *out_ptr = buf;
        *need_free = 1;
        *out_len = n;
        return 0;
    }
    PyArrayObject *arr = (PyArrayObject *)PyArray_FROM_OTF(obj, NPY_INT32, NPY_ARRAY_C_CONTIGUOUS);
    if (!arr) return -1;
    Py_ssize_t n = PyArray_SIZE(arr);
    int32_t *buf = (int32_t *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int32_t));
    if (!buf) { Py_DECREF(arr); PyErr_NoMemory(); return -1; }
    memcpy(buf, PyArray_DATA(arr), (size_t)n * sizeof(int32_t));
    Py_DECREF(arr);
    *out_ptr = buf;
    *need_free = 1;
    *out_len = n;
    return 0;
}

static int unpack_doubles(PyObject *obj, double **out_ptr, int *need_free, Py_ssize_t *out_len) {
    if (PyList_CheckExact(obj)) {
        Py_ssize_t n = PyList_GET_SIZE(obj);
        double *buf = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
        if (!buf) { PyErr_NoMemory(); return -1; }
        PyObject **items = ((PyListObject *)obj)->ob_item;
        for (Py_ssize_t i = 0; i < n; i++) {
            PyObject *it = items[i];
            if (PyFloat_CheckExact(it)) {
                buf[i] = PyFloat_AS_DOUBLE(it);
            } else {
                double v = PyFloat_AsDouble(it);
                if (v == -1.0 && PyErr_Occurred()) { free(buf); return -1; }
                buf[i] = v;
            }
        }
        *out_ptr = buf;
        *need_free = 1;
        *out_len = n;
        return 0;
    }
    PyArrayObject *arr = (PyArrayObject *)PyArray_FROM_OTF(obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    if (!arr) return -1;
    Py_ssize_t n = PyArray_SIZE(arr);
    double *buf = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    if (!buf) { Py_DECREF(arr); PyErr_NoMemory(); return -1; }
    memcpy(buf, PyArray_DATA(arr), (size_t)n * sizeof(double));
    Py_DECREF(arr);
    *out_ptr = buf;
    *need_free = 1;
    *out_len = n;
    return 0;
}

/* Returns None if fallback to scipy is needed (e.g. unsorted/duplicate indices or negative degree with normed). */
static PyObject *csr_laplacian(PyObject *self, PyObject *args) {
    PyObject *data_obj, *indices_obj, *indptr_obj;
    Py_ssize_t n;
    int normed;
    if (!PyArg_ParseTuple(args, "OOOnp", &data_obj, &indices_obj, &indptr_obj, &n, &normed)) {
        return NULL;
    }

    int32_t *indptr = NULL, *indices = NULL;
    double *data = NULL;
    int f1 = 0, f2 = 0, f3 = 0;
    Py_ssize_t n_indptr = 0, n_indices = 0, n_data = 0;

    if (unpack_ints32(indptr_obj, &indptr, &f1, &n_indptr) < 0) goto err;
    if (unpack_ints32(indices_obj, &indices, &f2, &n_indices) < 0) goto err;
    if (unpack_doubles(data_obj, &data, &f3, &n_data) < 0) goto err;

    if (n_indptr != n + 1 || n_indices != n_data) {
        goto fallback;
    }

    double *w = (double *)calloc((size_t)(n > 0 ? n : 1), sizeof(double));
    if (!w) { PyErr_NoMemory(); goto err; }

    Py_ssize_t offdiag_nz = 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        int32_t start = indptr[i];
        int32_t end = indptr[i + 1];
        if (start < 0 || end < start || end > n_indices) {
            free(w);
            goto fallback;
        }
        int32_t prev_col = -1;
        for (int32_t p = start; p < end; p++) {
            int32_t col = indices[p];
            if (col <= prev_col || col < 0 || col >= n) {
                free(w);
                goto fallback;
            }
            prev_col = col;
            double v = data[p];
            if (col != i) {
                w[col] += v;
                if (v != 0.0) offdiag_nz++;
            }
        }
    }

    Py_ssize_t diag_nz = 0;
    double *inv_sqrt = NULL;
    if (normed) {
        inv_sqrt = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
        if (!inv_sqrt) { free(w); PyErr_NoMemory(); goto err; }
        for (Py_ssize_t i = 0; i < n; i++) {
            if (w[i] < 0.0) {
                free(inv_sqrt);
                free(w);
                goto fallback;
            }
            if (w[i] != 0.0) {
                diag_nz++;
                inv_sqrt[i] = 1.0 / sqrt(w[i]);
            } else {
                inv_sqrt[i] = 1.0;
            }
        }
    } else {
        for (Py_ssize_t i = 0; i < n; i++) {
            if (w[i] != 0.0) diag_nz++;
        }
    }

    Py_ssize_t out_nnz = offdiag_nz + diag_nz;
    npy_intp d_nnz[1] = {out_nnz};
    npy_intp d_ptr[1] = {n + 1};
    PyObject *out_data_arr = PyArray_SimpleNew(1, d_nnz, NPY_DOUBLE);
    PyObject *out_idx_arr = PyArray_SimpleNew(1, d_nnz, NPY_INT32);
    PyObject *out_ptr_arr = PyArray_SimpleNew(1, d_ptr, NPY_INT32);
    if (!out_data_arr || !out_idx_arr || !out_ptr_arr) {
        Py_XDECREF(out_data_arr);
        Py_XDECREF(out_idx_arr);
        Py_XDECREF(out_ptr_arr);
        free(inv_sqrt);
        free(w);
        goto err;
    }

    double *odata = (double *)PyArray_DATA((PyArrayObject *)out_data_arr);
    int32_t *oidx = (int32_t *)PyArray_DATA((PyArrayObject *)out_idx_arr);
    int32_t *optr = (int32_t *)PyArray_DATA((PyArrayObject *)out_ptr_arr);

    int32_t pos = 0;
    optr[0] = 0;
    if (normed) {
        for (Py_ssize_t i = 0; i < n; i++) {
            int32_t start = indptr[i];
            int32_t end = indptr[i + 1];
            double si = -inv_sqrt[i];
            int diag_emitted = (w[i] == 0.0);
            for (int32_t p = start; p < end; p++) {
                int32_t col = indices[p];
                if (!diag_emitted && col >= i) {
                    oidx[pos] = (int32_t)i;
                    odata[pos] = 1.0;
                    pos++;
                    diag_emitted = 1;
                }
                if (col != i) {
                    double v = data[p];
                    if (v != 0.0) {
                        oidx[pos] = col;
                        odata[pos] = v * si * inv_sqrt[col];
                        pos++;
                    }
                }
            }
            if (!diag_emitted) {
                oidx[pos] = (int32_t)i;
                odata[pos] = 1.0;
                pos++;
            }
            optr[i + 1] = pos;
        }
    } else {
        for (Py_ssize_t i = 0; i < n; i++) {
            int32_t start = indptr[i];
            int32_t end = indptr[i + 1];
            double wi = w[i];
            int diag_emitted = (wi == 0.0);
            for (int32_t p = start; p < end; p++) {
                int32_t col = indices[p];
                if (!diag_emitted && col >= i) {
                    oidx[pos] = (int32_t)i;
                    odata[pos] = wi;
                    pos++;
                    diag_emitted = 1;
                }
                if (col != i) {
                    double v = data[p];
                    if (v != 0.0) {
                        oidx[pos] = col;
                        odata[pos] = -v;
                        pos++;
                    }
                }
            }
            if (!diag_emitted) {
                oidx[pos] = (int32_t)i;
                odata[pos] = wi;
                pos++;
            }
            optr[i + 1] = pos;
        }
    }

    free(inv_sqrt);
    free(w);
    if (f1) free(indptr);
    if (f2) free(indices);
    if (f3) free(data);

    PyObject *ret = PyTuple_New(3);
    if (!ret) {
        Py_DECREF(out_data_arr);
        Py_DECREF(out_idx_arr);
        Py_DECREF(out_ptr_arr);
        return NULL;
    }
    PyTuple_SET_ITEM(ret, 0, out_data_arr);
    PyTuple_SET_ITEM(ret, 1, out_idx_arr);
    PyTuple_SET_ITEM(ret, 2, out_ptr_arr);
    return ret;

fallback:
    if (f1) free(indptr);
    if (f2) free(indices);
    if (f3) free(data);
    Py_RETURN_NONE;

err:
    if (f1) free(indptr);
    if (f2) free(indices);
    if (f3) free(data);
    return NULL;
}

static PyMethodDef methods[] = {
    {"csr_laplacian", csr_laplacian, METH_VARARGS, "Fast CSR graph Laplacian"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_laplacian_ext",
    NULL,
    -1,
    methods
};

PyMODINIT_FUNC PyInit__laplacian_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
