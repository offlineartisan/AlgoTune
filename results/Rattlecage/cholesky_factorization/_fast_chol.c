#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

extern void dpotrf_(char *uplo, int *n, double *a, int *lda, int *info);
extern void dtrtri_(char *uplo, char *diag, int *n, double *a, int *lda, int *info);
extern void cblas_dgemm(int order, int transa, int transb, int m, int n, int k,
                        double alpha, const double *a, int lda, const double *b, int ldb,
                        double beta, double *c, int ldc);
extern void cblas_dsyrk(int order, int uplo, int trans, int n, int k,
                        double alpha, const double *a, int lda,
                        double beta, double *c, int ldc);

#define CBLAS_ROW_MAJOR 101
#define CBLAS_LOWER 122
#define CBLAS_NO_TRANS 111
#define CBLAS_TRANS 112

static double *g_L11_inv = NULL;
static double *g_panel = NULL;
static size_t g_panel_cap = 0;

static PyObject *fast_cholesky(PyObject *self, PyObject *args) {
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
    PyArrayObject *L_arr = (PyArrayObject *)PyArray_SimpleNew(2, dims, NPY_DOUBLE);
    if (!L_arr) {
        Py_DECREF(a_arr);
        return NULL;
    }

    const double *A = (const double *)PyArray_DATA(a_arr);
    double *L = (double *)PyArray_DATA(L_arr);

    // Copy lower triangle and zero upper triangle in one pass
    for (int i = 0; i < n; ++i) {
        const double *src = A + (size_t)i * n;
        double *dst = L + (size_t)i * n;
        memcpy(dst, src, (size_t)(i + 1) * sizeof(double));
        if (i + 1 < n) {
            memset(dst + i + 1, 0, (size_t)(n - i - 1) * sizeof(double));
        }
    }
    Py_DECREF(a_arr);

    const int NB = 128;
    if (n <= NB) {
        char uplo = 'U';
        int info = 0;
        dpotrf_(&uplo, &n, L, &n, &info);
        if (info != 0) {
            Py_DECREF(L_arr);
            PyErr_SetString(PyExc_ValueError, "Matrix is not positive definite");
            return NULL;
        }
        return (PyObject *)L_arr;
    }

    if (!g_L11_inv) {
        g_L11_inv = (double *)malloc((size_t)NB * (size_t)NB * sizeof(double));
    }
    size_t need = (size_t)n * (size_t)NB;
    if (need > g_panel_cap) {
        free(g_panel);
        g_panel = (double *)malloc(need * sizeof(double));
        g_panel_cap = g_panel ? need : 0;
    }
    if (!g_L11_inv || !g_panel) {
        Py_DECREF(L_arr);
        return PyErr_NoMemory();
    }

    char uplo_u = 'U';
    char diag_n = 'N';
    int info = 0;

    for (int j = 0; j < n; j += NB) {
        int jb = (j + NB <= n) ? NB : (n - j);
        double *A11 = L + (size_t)j * n + j;

        dpotrf_(&uplo_u, &jb, A11, &n, &info);
        if (info != 0) {
            Py_DECREF(L_arr);
            PyErr_SetString(PyExc_ValueError, "Matrix is not positive definite");
            return NULL;
        }

        int rem = n - (j + jb);
        if (rem > 0) {
            for (int r = 0; r < jb; ++r) {
                memcpy(g_L11_inv + (size_t)r * jb, A11 + (size_t)r * n, (size_t)(r + 1) * sizeof(double));
                if (r + 1 < jb) {
                    memset(g_L11_inv + (size_t)r * jb + r + 1, 0, (size_t)(jb - r - 1) * sizeof(double));
                }
            }
            dtrtri_(&uplo_u, &diag_n, &jb, g_L11_inv, &jb, &info);
            if (info != 0) {
                Py_DECREF(L_arr);
                PyErr_SetString(PyExc_ValueError, "Matrix is not positive definite");
                return NULL;
            }

            double *A21 = L + (size_t)(j + jb) * n + j;
            for (int r = 0; r < rem; ++r) {
                memcpy(g_panel + (size_t)r * jb, A21 + (size_t)r * n, (size_t)jb * sizeof(double));
            }
            cblas_dgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_TRANS,
                        rem, jb, jb, 1.0, g_panel, jb, g_L11_inv, jb, 0.0, A21, n);

            double *A22 = A21 + jb;
            cblas_dsyrk(CBLAS_ROW_MAJOR, CBLAS_LOWER, CBLAS_NO_TRANS,
                        rem, jb, -1.0, A21, n, 1.0, A22, n);
        }
    }

    return (PyObject *)L_arr;
}

static PyMethodDef Methods[] = {
    {"cholesky", fast_cholesky, METH_VARARGS, "Fast blocked dtrtri+dgemm+dsyrk Cholesky"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_fast_chol", NULL, -1, Methods
};

PyMODINIT_FUNC PyInit__fast_chol(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
