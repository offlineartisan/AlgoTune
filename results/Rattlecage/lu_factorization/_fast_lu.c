#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <stdlib.h>
#include <string.h>

extern void dgetrf_(int *m, int *n, double *a, int *lda, int *ipiv, int *info);

static PyObject *fast_lu(PyObject *self, PyObject *args) {
    PyObject *a_obj;
    if (!PyArg_ParseTuple(args, "O", &a_obj)) {
        return NULL;
    }
    PyArrayObject *a_arr = (PyArrayObject *)PyArray_FROM_OTF(
        a_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!a_arr) return NULL;
    if (PyArray_NDIM(a_arr) != 2 || PyArray_DIM(a_arr, 0) != PyArray_DIM(a_arr, 1)) {
        Py_DECREF(a_arr);
        PyErr_SetString(PyExc_ValueError, "Input matrix must be 2D square");
        return NULL;
    }

    int n = (int)PyArray_DIM(a_arr, 0);
    npy_intp dims[2] = {n, n};

    PyArrayObject *P_arr = (PyArrayObject *)PyArray_ZEROS(2, dims, NPY_DOUBLE, 0);
    PyArrayObject *L_arr = (PyArrayObject *)PyArray_SimpleNew(2, dims, NPY_DOUBLE);
    PyArrayObject *U_arr = (PyArrayObject *)PyArray_SimpleNew(2, dims, NPY_DOUBLE);
    if (!P_arr || !L_arr || !U_arr) {
        Py_XDECREF(P_arr); Py_XDECREF(L_arr); Py_XDECREF(U_arr); Py_DECREF(a_arr);
        return NULL;
    }

    if (n == 0) {
        Py_DECREF(a_arr);
        return Py_BuildValue("(NNN)", P_arr, L_arr, U_arr);
    }

    double *B = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
    int *ipiv = (int *)malloc((size_t)n * sizeof(int));
    int *perm = (int *)malloc((size_t)n * sizeof(int));
    if (!B || !ipiv || !perm) {
        free(B); free(ipiv); free(perm);
        Py_DECREF(P_arr); Py_DECREF(L_arr); Py_DECREF(U_arr); Py_DECREF(a_arr);
        return PyErr_NoMemory();
    }

    const double *A = (const double *)PyArray_DATA(a_arr);

    // Cache-blocked transpose: A (row-major) -> B (col-major, i.e. B[j*n + i] = A[i*n + j])
    const int BS = 32;
    for (int ii = 0; ii < n; ii += BS) {
        int i_end = (ii + BS < n) ? (ii + BS) : n;
        for (int jj = 0; jj < n; jj += BS) {
            int j_end = (jj + BS < n) ? (jj + BS) : n;
            for (int i = ii; i < i_end; ++i) {
                const double *ai = A + (size_t)i * n;
                for (int j = jj; j < j_end; ++j) {
                    B[(size_t)j * n + i] = ai[j];
                }
            }
        }
    }
    Py_DECREF(a_arr);

    int info = 0;
    dgetrf_(&n, &n, B, &n, ipiv, &info);

    double *P = (double *)PyArray_DATA(P_arr);
    double *L = (double *)PyArray_DATA(L_arr);
    double *U = (double *)PyArray_DATA(U_arr);

    for (int i = 0; i < n; ++i) perm[i] = i;
    for (int i = 0; i < n; ++i) {
        int piv = ipiv[i] - 1;
        if (piv != i) {
            int tmp = perm[i];
            perm[i] = perm[piv];
            perm[piv] = tmp;
        }
    }
    for (int i = 0; i < n; ++i) {
        P[(size_t)perm[i] * n + i] = 1.0;
    }

    // Cache-blocked unpack from col-major B into row-major L and U
    for (int ii = 0; ii < n; ii += BS) {
        int i_end = (ii + BS < n) ? (ii + BS) : n;
        for (int jj = 0; jj < n; jj += BS) {
            int j_end = (jj + BS < n) ? (jj + BS) : n;
            if (j_end <= ii) {
                // Strictly below diagonal: L = B^T, U = 0
                for (int i = ii; i < i_end; ++i) {
                    double *li = L + (size_t)i * n;
                    double *ui = U + (size_t)i * n;
                    for (int j = jj; j < j_end; ++j) {
                        li[j] = B[(size_t)j * n + i];
                        ui[j] = 0.0;
                    }
                }
            } else if (i_end <= jj) {
                // Strictly above diagonal: L = 0, U = B^T
                for (int i = ii; i < i_end; ++i) {
                    double *li = L + (size_t)i * n;
                    double *ui = U + (size_t)i * n;
                    for (int j = jj; j < j_end; ++j) {
                        li[j] = 0.0;
                        ui[j] = B[(size_t)j * n + i];
                    }
                }
            } else {
                // Diagonal block
                for (int i = ii; i < i_end; ++i) {
                    double *li = L + (size_t)i * n;
                    double *ui = U + (size_t)i * n;
                    for (int j = jj; j < j_end; ++j) {
                        if (j < i) {
                            li[j] = B[(size_t)j * n + i];
                            ui[j] = 0.0;
                        } else if (j == i) {
                            li[j] = 1.0;
                            ui[j] = B[(size_t)j * n + i];
                        } else {
                            li[j] = 0.0;
                            ui[j] = B[(size_t)j * n + i];
                        }
                    }
                }
            }
        }
    }

    free(B);
    free(ipiv);
    free(perm);
    return Py_BuildValue("(NNN)", P_arr, L_arr, U_arr);
}

static PyMethodDef Methods[] = {
    {"lu_factorize", fast_lu, METH_VARARGS, "Fast OpenBLAS LU factorization"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_fast_lu", NULL, -1, Methods
};

PyMODINIT_FUNC PyInit__fast_lu(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
