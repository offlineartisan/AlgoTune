#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* Fast antiparallel Chebyshev center solver with mathematical optimality certificate.
 * Returns None if the input does not match the certified fast path (caller falls back to LP). */
static PyObject *solve_chebyshev_fast(PyObject *self, PyObject *args) {
    PyObject *a_obj, *b_obj;
    if (!PyArg_ParseTuple(args, "OO", &a_obj, &b_obj)) return NULL;

    if (!PyList_CheckExact(a_obj) || !PyList_CheckExact(b_obj)) {
        Py_RETURN_NONE;
    }

    Py_ssize_t M = PyList_GET_SIZE(a_obj);
    Py_ssize_t nb = PyList_GET_SIZE(b_obj);
    if (M <= 0 || M != nb || (M & 1) != 0) {
        Py_RETURN_NONE;
    }
    Py_ssize_t m = M / 2;

    PyObject *row0 = PyList_GET_ITEM(a_obj, 0);
    if (!PyList_CheckExact(row0)) Py_RETURN_NONE;
    Py_ssize_t n = PyList_GET_SIZE(row0);
    if (n <= 0 || m > n) Py_RETURN_NONE;

    double *A = (double *)malloc((size_t)(m * n) * sizeof(double));
    double *b1 = (double *)malloc((size_t)m * sizeof(double));
    double *b2 = (double *)malloc((size_t)m * sizeof(double));
    if (!A || !b1 || !b2) {
        free(A); free(b1); free(b2);
        PyErr_NoMemory();
        return NULL;
    }

    PyObject **a_rows = ((PyListObject *)a_obj)->ob_item;
    PyObject **b_items = ((PyListObject *)b_obj)->ob_item;

    for (Py_ssize_t i = 0; i < m; i++) {
        PyObject *r1 = a_rows[i];
        PyObject *r2 = a_rows[m + i];
        if (!PyList_CheckExact(r1) || !PyList_CheckExact(r2) ||
            PyList_GET_SIZE(r1) != n || PyList_GET_SIZE(r2) != n) {
            free(A); free(b1); free(b2);
            Py_RETURN_NONE;
        }
        PyObject **p1 = ((PyListObject *)r1)->ob_item;
        PyObject **p2 = ((PyListObject *)r2)->ob_item;
        double *Ai = A + i * n;
        for (Py_ssize_t j = 0; j < n; j++) {
            double v1 = PyFloat_CheckExact(p1[j]) ? PyFloat_AS_DOUBLE(p1[j]) : PyFloat_AsDouble(p1[j]);
            double v2 = PyFloat_CheckExact(p2[j]) ? PyFloat_AS_DOUBLE(p2[j]) : PyFloat_AsDouble(p2[j]);
            if (fabs(v1 + v2) > 1e-12 * (1.0 + fabs(v1))) {
                free(A); free(b1); free(b2);
                Py_RETURN_NONE;
            }
            Ai[j] = v1;
        }
        b1[i] = PyFloat_CheckExact(b_items[i]) ? PyFloat_AS_DOUBLE(b_items[i]) : PyFloat_AsDouble(b_items[i]);
        b2[i] = PyFloat_CheckExact(b_items[m + i]) ? PyFloat_AS_DOUBLE(b_items[m + i]) : PyFloat_AsDouble(b_items[m + i]);
    }
    if (PyErr_Occurred()) {
        free(A); free(b1); free(b2);
        return NULL;
    }

    /* Compute Gram matrix G = A * A^T (m x m, lower triangular) */
    double *G = (double *)malloc((size_t)(m * m) * sizeof(double));
    double *rhs = (double *)malloc((size_t)m * sizeof(double));
    double *norms = (double *)malloc((size_t)m * sizeof(double));
    if (!G || !rhs || !norms) {
        free(A); free(b1); free(b2); free(G); free(rhs); free(norms);
        PyErr_NoMemory();
        return NULL;
    }

    double r_upper = 1e300;
    for (Py_ssize_t i = 0; i < m; i++) {
        const double *Ai = A + i * n;
        for (Py_ssize_t k = 0; k <= i; k++) {
            const double *Ak = A + k * n;
            double s = 0.0;
            for (Py_ssize_t j = 0; j < n; j++) {
                s += Ai[j] * Ak[j];
            }
            G[i * m + k] = s;
        }
        double norm_i = sqrt(G[i * m + i]);
        if (norm_i <= 1e-15) {
            free(A); free(b1); free(b2); free(G); free(rhs); free(norms);
            Py_RETURN_NONE;
        }
        norms[i] = norm_i;
        double ri = 0.5 * (b1[i] + b2[i]) / norm_i;
        if (ri < r_upper) r_upper = ri;
        rhs[i] = 0.5 * (b1[i] - b2[i]);
    }

    /* Cholesky factorization G = L * L^T in place (lower triangular) */
    for (Py_ssize_t j = 0; j < m; j++) {
        double diag = G[j * m + j];
        for (Py_ssize_t k = 0; k < j; k++) {
            double v = G[j * m + k];
            diag -= v * v;
        }
        if (diag <= 1e-12) {
            free(A); free(b1); free(b2); free(G); free(rhs); free(norms);
            Py_RETURN_NONE;
        }
        double ljj = sqrt(diag);
        G[j * m + j] = ljj;
        double inv_ljj = 1.0 / ljj;
        for (Py_ssize_t i = j + 1; i < m; i++) {
            double s = G[i * m + j];
            for (Py_ssize_t k = 0; k < j; k++) {
                s -= G[i * m + k] * G[j * m + k];
            }
            G[i * m + j] = s * inv_ljj;
        }
    }

    /* Forward substitution L * y = rhs */
    for (Py_ssize_t i = 0; i < m; i++) {
        double s = rhs[i];
        const double *Gi = G + i * m;
        for (Py_ssize_t k = 0; k < i; k++) {
            s -= Gi[k] * rhs[k];
        }
        rhs[i] = s / Gi[i];
    }
    /* Backward substitution L^T * z = y */
    for (Py_ssize_t i = m - 1; i >= 0; i--) {
        double s = rhs[i];
        for (Py_ssize_t k = i + 1; k < m; k++) {
            s -= G[k * m + i] * rhs[k];
        }
        rhs[i] = s / G[i * m + i];
    }

    /* Compute x = A^T * z */
    double *x = (double *)calloc((size_t)n, sizeof(double));
    if (!x) {
        free(A); free(b1); free(b2); free(G); free(rhs); free(norms);
        PyErr_NoMemory();
        return NULL;
    }
    for (Py_ssize_t i = 0; i < m; i++) {
        double zi = rhs[i];
        const double *Ai = A + i * n;
        for (Py_ssize_t j = 0; j < n; j++) {
            x[j] += zi * Ai[j];
        }
    }

    /* Verify optimality certificate: r_achieved >= r_upper - 1e-8 */
    double r_ach = 1e300;
    for (Py_ssize_t i = 0; i < m; i++) {
        const double *Ai = A + i * n;
        double ax = 0.0;
        for (Py_ssize_t j = 0; j < n; j++) ax += Ai[j] * x[j];
        double r1 = (b1[i] - ax) / norms[i];
        double r2 = (b2[i] + ax) / norms[i];
        if (r1 < r_ach) r_ach = r1;
        if (r2 < r_ach) r_ach = r2;
    }

    free(A); free(b1); free(b2); free(G); free(rhs); free(norms);

    if (!isfinite(r_ach) || r_ach < r_upper - 1e-8) {
        free(x);
        Py_RETURN_NONE;
    }

    npy_intp dims[1] = {n};
    PyObject *arr = PyArray_SimpleNew(1, dims, NPY_DOUBLE);
    if (!arr) { free(x); return NULL; }
    memcpy(PyArray_DATA((PyArrayObject *)arr), x, (size_t)n * sizeof(double));
    free(x);
    return arr;
}

static PyMethodDef methods[] = {
    {"solve_chebyshev_fast", solve_chebyshev_fast, METH_VARARGS, "Fast certified Chebyshev center"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_chebyshev_ext",
    NULL,
    -1,
    methods
};

PyMODINIT_FUNC PyInit__chebyshev_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
