#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <stdlib.h>
#include <string.h>

// Fast C builder for exact conic CSC matrix A (eliminates Python loop overhead in group_lasso)
static PyObject *build_csc(PyObject *self, PyObject *args) {
    PyArrayObject *x_indptr_arr, *x_indices_arr, *x_data_arr, *inv_arr;
    int n, p, m;
    if (!PyArg_ParseTuple(args, "O!O!O!O!iii",
                          &PyArray_Type, &x_indptr_arr,
                          &PyArray_Type, &x_indices_arr,
                          &PyArray_Type, &x_data_arr,
                          &PyArray_Type, &inv_arr,
                          &n, &p, &m)) {
        return NULL;
    }

    const int *x_indptr = (const int *)PyArray_DATA(x_indptr_arr);
    const int *x_indices = (const int *)PyArray_DATA(x_indices_arr);
    const double *x_data = (const double *)PyArray_DATA(x_data_arr);
    const int *inv = (const int *)PyArray_DATA(inv_arr);

    int pm = p * m;
    int nvars = pm + 1 + 3 * n + m;
    int n_eq = p * (m - 1);
    int off_ineq = n_eq;
    int off_soc = off_ineq + n;
    int off_exp1 = off_soc + m * (1 + p);
    int off_exp2 = off_exp1 + 3 * n;

    // Map (j, g) with inv[j] != g to row-major equality index 0..n_eq-1
    int *eq_row_map = (int *)malloc((size_t)pm * sizeof(int));
    if (!eq_row_map) return PyErr_NoMemory();
    int eq_cnt = 0;
    for (int j = 0; j < p; ++j) {
        int ij = inv[j];
        for (int g = 0; g < m; ++g) {
            eq_row_map[j * m + g] = (g != ij) ? (eq_cnt++) : -1;
        }
    }

    npy_intp ptr_dim[1] = {nvars + 1};
    PyArrayObject *indptr_arr = (PyArrayObject *)PyArray_SimpleNew(1, ptr_dim, NPY_INT32);
    if (!indptr_arr) { free(eq_row_map); return NULL; }
    int *indptr = (int *)PyArray_DATA(indptr_arr);

    int pos = 0;
    indptr[0] = 0;
    for (int g = 0; g < m; ++g) {
        for (int j = 0; j < p; ++j) {
            int er = eq_row_map[j * m + g];
            int xnnz = x_indptr[j + 1] - x_indptr[j];
            pos += (er >= 0 ? 1 : 0) + 1 + xnnz;
            indptr[g * p + j + 1] = pos;
        }
    }
    // beta0
    pos += n;
    indptr[pm + 1] = pos;
    // t[0..n-1]
    for (int i = 0; i < n; ++i) { pos += 2; indptr[pm + 2 + i] = pos; }
    // s_grp[0..m-1]
    for (int g = 0; g < m; ++g) { pos += 1; indptr[pm + 1 + n + g + 1] = pos; }
    // u[0..n-1], v[0..n-1]
    for (int i = 0; i < 2 * n; ++i) { pos += 2; indptr[pm + 1 + n + m + i + 1] = pos; }

    npy_intp nnz_dim[1] = {pos};
    PyArrayObject *indices_arr = (PyArrayObject *)PyArray_SimpleNew(1, nnz_dim, NPY_INT32);
    PyArrayObject *data_arr = (PyArrayObject *)PyArray_SimpleNew(1, nnz_dim, NPY_DOUBLE);
    if (!indices_arr || !data_arr) {
        free(eq_row_map);
        Py_DECREF(indptr_arr); Py_XDECREF(indices_arr); Py_XDECREF(data_arr);
        return NULL;
    }

    int *indices = (int *)PyArray_DATA(indices_arr);
    double *data = (double *)PyArray_DATA(data_arr);

    int k = 0;
    for (int g = 0; g < m; ++g) {
        int soc_base = off_soc + g * (1 + p) + 1;
        for (int j = 0; j < p; ++j) {
            int er = eq_row_map[j * m + g];
            if (er >= 0) {
                indices[k] = er;
                data[k] = 1.0;
                ++k;
            }
            indices[k] = soc_base + j;
            data[k] = -1.0;
            ++k;
            int s0 = x_indptr[j], s1 = x_indptr[j + 1];
            for (int t = s0; t < s1; ++t) {
                indices[k] = off_exp2 + 3 * x_indices[t];
                data[k] = -x_data[t];
                ++k;
            }
        }
    }
    free(eq_row_map);

    // beta0
    for (int i = 0; i < n; ++i) {
        indices[k] = off_exp2 + 3 * i;
        data[k] = -1.0;
        ++k;
    }
    // t[0..n-1]
    for (int i = 0; i < n; ++i) {
        indices[k] = off_exp1 + 3 * i; data[k] = 1.0; ++k;
        indices[k] = off_exp2 + 3 * i; data[k] = 1.0; ++k;
    }
    // s_grp[0..m-1]
    for (int g = 0; g < m; ++g) {
        indices[k] = off_soc + g * (1 + p); data[k] = -1.0; ++k;
    }
    // u[0..n-1]
    for (int i = 0; i < n; ++i) {
        indices[k] = off_ineq + i;         data[k] = 1.0;  ++k;
        indices[k] = off_exp1 + 3 * i + 2; data[k] = -1.0; ++k;
    }
    // v[0..n-1]
    for (int i = 0; i < n; ++i) {
        indices[k] = off_ineq + i;         data[k] = 1.0;  ++k;
        indices[k] = off_exp2 + 3 * i + 2; data[k] = -1.0; ++k;
    }

    return Py_BuildValue("(NNN)", data_arr, indices_arr, indptr_arr);
}

static PyMethodDef Methods[] = {
    {"build_csc", build_csc, METH_VARARGS, "Fast C CSC builder for group lasso"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_fast_glasso_csc", NULL, -1, Methods
};

PyMODINIT_FUNC PyInit__fast_glasso_csc(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
