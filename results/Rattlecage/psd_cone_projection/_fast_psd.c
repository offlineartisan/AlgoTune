#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

extern void ssyevd_(char *jobz, char *uplo, int *n, float *a, int *lda,
                    float *w, float *work, int *lwork, int *iwork, int *liwork, int *info);
extern void dsyevd_(char *jobz, char *uplo, int *n, double *a, int *lda,
                    double *w, double *work, int *lwork, int *iwork, int *liwork, int *info);
extern void cblas_dsyrk(int order, int uplo, int trans, int n, int k,
                        double alpha, const double *a, int lda,
                        double beta, double *c, int ldc);

#define CBLAS_COL_MAJOR 102
#define CBLAS_LOWER 122
#define CBLAS_NO_TRANS 111

static PyObject *fast_psd_project(PyObject *self, PyObject *args) {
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
    if (n == 0) {
        Py_DECREF(a_arr);
        return PyArray_ZEROS(2, dims, NPY_DOUBLE, 0);
    }

    const double *A = (const double *)PyArray_DATA(a_arr);
    size_t nn = (size_t)n * (size_t)n;

    double max_abs = 0.0;
    for (size_t i = 0; i < nn; ++i) {
        double v = fabs(A[i]);
        if (v > max_abs) max_abs = v;
    }
    if (max_abs == 0.0) {
        Py_DECREF(a_arr);
        return PyArray_ZEROS(2, dims, NPY_DOUBLE, 0);
    }

    int lwork = 1 + 6 * n + 2 * n * n;
    int liwork = 3 + 5 * n;
    char jobz = 'V', uplo = 'L';
    int info = 0;

    PyArrayObject *X_arr = (PyArrayObject *)PyArray_SimpleNew(2, dims, NPY_DOUBLE);
    if (!X_arr) { Py_DECREF(a_arr); return NULL; }
    double *X = (double *)PyArray_DATA(X_arr);

    if (n >= 40) {
        float *Bf = (float *)malloc(nn * sizeof(float));
        float *wf = (float *)malloc((size_t)n * sizeof(float));
        float *workf = (float *)malloc((size_t)lwork * sizeof(float));
        int *iwork = (int *)malloc((size_t)liwork * sizeof(int));
        if (!Bf || !wf || !workf || !iwork) {
            free(Bf); free(wf); free(workf); free(iwork);
            Py_DECREF(X_arr); Py_DECREF(a_arr);
            return PyErr_NoMemory();
        }
        double inv_scale = 1.0 / max_abs;
        for (size_t i = 0; i < nn; ++i) {
            Bf[i] = (float)(A[i] * inv_scale);
        }
        ssyevd_(&jobz, &uplo, &n, Bf, &n, wf, workf, &lwork, iwork, &liwork, &info);
        if (info == 0) {
            int first_pos = n;
            for (int i = 0; i < n; ++i) {
                if (wf[i] > 0.0f) {
                    first_pos = i;
                    break;
                }
            }
            int m = n - first_pos;
            if (m == 0) {
                memset(X, 0, nn * sizeof(double));
            } else if (m == n) {
                for (int i = 0; i < n; ++i) {
                    for (int j = i; j < n; ++j) {
                        double v = 0.5 * (A[(size_t)i * n + j] + A[(size_t)j * n + i]);
                        X[(size_t)i * n + j] = v;
                        X[(size_t)j * n + i] = v;
                    }
                }
            } else {
                double *Vp = (double *)malloc((size_t)n * (size_t)m * sizeof(double));
                if (!Vp) {
                    free(Bf); free(wf); free(workf); free(iwork);
                    Py_DECREF(X_arr); Py_DECREF(a_arr);
                    return PyErr_NoMemory();
                }
                for (int col = 0; col < m; ++col) {
                    int src_col = first_pos + col;
                    double s = sqrt((double)wf[src_col] * max_abs);
                    const float *src = Bf + (size_t)src_col * n;
                    double *dst = Vp + (size_t)col * n;
                    for (int row = 0; row < n; ++row) {
                        dst[row] = (double)src[row] * s;
                    }
                }
                cblas_dsyrk(CBLAS_COL_MAJOR, CBLAS_LOWER, CBLAS_NO_TRANS,
                            n, m, 1.0, Vp, n, 0.0, X, n);
                free(Vp);
                // X is symmetric: lower col-major == upper row-major; mirror to lower row-major
                for (int j = 0; j < n; ++j) {
                    for (int i = j + 1; i < n; ++i) {
                        X[(size_t)i * n + j] = X[(size_t)j * n + i];
                    }
                }
            }
            free(Bf); free(wf); free(workf); free(iwork);
            Py_DECREF(a_arr);
            return (PyObject *)X_arr;
        }
        free(Bf); free(wf); free(workf); free(iwork);
    }

    // Float64 fallback / small n
    double *B = (double *)malloc(nn * sizeof(double));
    double *w = (double *)malloc((size_t)n * sizeof(double));
    double *work = (double *)malloc((size_t)lwork * sizeof(double));
    int *iwork = (int *)malloc((size_t)liwork * sizeof(int));
    if (!B || !w || !work || !iwork) {
        free(B); free(w); free(work); free(iwork);
        Py_DECREF(X_arr); Py_DECREF(a_arr);
        return PyErr_NoMemory();
    }
    memcpy(B, A, nn * sizeof(double));
    Py_DECREF(a_arr);

    dsyevd_(&jobz, &uplo, &n, B, &n, w, work, &lwork, iwork, &liwork, &info);
    int first_pos = n;
    for (int i = 0; i < n; ++i) {
        if (w[i] > 0.0) { first_pos = i; break; }
    }
    int m = n - first_pos;
    if (m == 0) {
        memset(X, 0, nn * sizeof(double));
    } else {
        for (int col = first_pos; col < n; ++col) {
            double s = sqrt(w[col]);
            double *colp = B + (size_t)col * n;
            for (int row = 0; row < n; ++row) colp[row] *= s;
        }
        cblas_dsyrk(CBLAS_COL_MAJOR, CBLAS_LOWER, CBLAS_NO_TRANS,
                    n, m, 1.0, B + (size_t)first_pos * n, n, 0.0, X, n);
        for (int j = 0; j < n; ++j) {
            for (int i = j + 1; i < n; ++i) {
                X[(size_t)i * n + j] = X[(size_t)j * n + i];
            }
        }
    }
    free(B); free(w); free(work); free(iwork);
    return (PyObject *)X_arr;
}

static PyMethodDef Methods[] = {
    {"psd_project", fast_psd_project, METH_VARARGS, "Fast OpenBLAS PSD cone projection"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_fast_psd", NULL, -1, Methods
};

PyMODINIT_FUNC PyInit__fast_psd(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
