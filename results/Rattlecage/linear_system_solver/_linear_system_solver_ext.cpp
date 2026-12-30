#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <openblas/cblas.h>
#include <openblas/lapacke.h>
#include <vector>
#include <cmath>
#include <cstring>

static std::vector<double> g_A64;
static std::vector<float> g_A32;
static std::vector<double> g_b64;
static std::vector<double> g_x64;
static std::vector<double> g_r64;
static std::vector<float> g_x32;
static std::vector<lapack_int> g_ipiv;

static PyObject* solve_linear_system(PyObject* self, PyObject* args) {
    PyObject *A_obj, *b_obj;
    if (!PyArg_ParseTuple(args, "OO", &A_obj, &b_obj)) return NULL;

    int n = 0;
    bool parsed = false;

    // Fast path: Python list of lists
    if (PyList_CheckExact(A_obj) && PyList_CheckExact(b_obj)) {
        n = (int)PyList_GET_SIZE(b_obj);
        if (n == 0) return PyList_New(0);
        size_t nn = (size_t)n * n;
        if (g_A64.size() < nn) g_A64.resize(nn);
        if (g_b64.size() < (size_t)n) g_b64.resize(n);

        double* __restrict__ A64 = g_A64.data();
        double* __restrict__ b64 = g_b64.data();

        PyObject** b_items = ((PyListObject*)b_obj)->ob_item;
        for (int i = 0; i < n; ++i) {
            PyObject* it = b_items[i];
            b64[i] = PyFloat_CheckExact(it) ? PyFloat_AS_DOUBLE(it) : PyFloat_AsDouble(it);
        }

        if (n > 64) {
            if (g_A32.size() < nn) g_A32.resize(nn);
            float* __restrict__ A32 = g_A32.data();
            PyObject** rows = ((PyListObject*)A_obj)->ob_item;
            for (int i = 0; i < n; ++i) {
                PyObject* row = rows[i];
                double* __restrict__ dst64 = A64 + (size_t)i * n;
                float* __restrict__ dst32 = A32 + (size_t)i * n;
                if (PyList_CheckExact(row)) {
                    PyObject** cols = ((PyListObject*)row)->ob_item;
                    for (int j = 0; j < n; ++j) {
                        PyObject* it = cols[j];
                        double v = PyFloat_CheckExact(it) ? PyFloat_AS_DOUBLE(it) : PyFloat_AsDouble(it);
                        dst64[j] = v;
                        dst32[j] = (float)v;
                    }
                } else {
                    PyObject* rseq = PySequence_Fast(row, "row");
                    if (!rseq) return NULL;
                    PyObject** cols = PySequence_Fast_ITEMS(rseq);
                    for (int j = 0; j < n; ++j) {
                        double v = PyFloat_AsDouble(cols[j]);
                        dst64[j] = v;
                        dst32[j] = (float)v;
                    }
                    Py_DECREF(rseq);
                }
            }
        } else {
            PyObject** rows = ((PyListObject*)A_obj)->ob_item;
            for (int i = 0; i < n; ++i) {
                PyObject* row = rows[i];
                double* __restrict__ dst64 = A64 + (size_t)i * n;
                PyObject** cols = ((PyListObject*)row)->ob_item;
                for (int j = 0; j < n; ++j) {
                    PyObject* it = cols[j];
                    dst64[j] = PyFloat_CheckExact(it) ? PyFloat_AS_DOUBLE(it) : PyFloat_AsDouble(it);
                }
            }
        }
        if (PyErr_Occurred()) return NULL;
        parsed = true;
    }

    if (!parsed) {
        PyArrayObject* a_arr = (PyArrayObject*)PyArray_FROM_OTF(A_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
        PyArrayObject* b_arr = (PyArrayObject*)PyArray_FROM_OTF(b_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
        if (!a_arr || !b_arr) { Py_XDECREF(a_arr); Py_XDECREF(b_arr); return NULL; }
        n = (int)PyArray_DIM(b_arr, 0);
        size_t nn = (size_t)n * n;
        if (g_A64.size() < nn) g_A64.resize(nn);
        if (g_b64.size() < (size_t)n) g_b64.resize(n);
        std::memcpy(g_A64.data(), PyArray_DATA(a_arr), nn * sizeof(double));
        std::memcpy(g_b64.data(), PyArray_DATA(b_arr), (size_t)n * sizeof(double));
        if (n > 64) {
            if (g_A32.size() < nn) g_A32.resize(nn);
            const double* s = g_A64.data();
            float* d = g_A32.data();
            for (size_t i = 0; i < nn; ++i) d[i] = (float)s[i];
        }
        Py_DECREF(a_arr);
        Py_DECREF(b_arr);
    }

    if (g_ipiv.size() < (size_t)n) g_ipiv.resize(n);
    if (g_x64.size() < (size_t)n) g_x64.resize(n);

    bool solved = false;
    if (n > 64) {
        if (g_r64.size() < (size_t)n) g_r64.resize(n);
        if (g_x32.size() < (size_t)n) g_x32.resize(n);

        // Row-major A32 interpreted as COL_MAJOR is A^T!
        // Factor A^T = P*L*U without transposing!
        lapack_int info = LAPACKE_sgetrf(LAPACK_COL_MAJOR, n, n, g_A32.data(), n, g_ipiv.data());
        if (info == 0) {
            double b_norm2 = 0.0;
            for (int i = 0; i < n; ++i) {
                g_x32[i] = (float)g_b64[i];
                b_norm2 += g_b64[i] * g_b64[i];
            }
            double tol_res = 1e-9 * (1.0 + std::sqrt(b_norm2));

            // Solve (A^T)^T x = A x = b
            info = LAPACKE_sgetrs(LAPACK_COL_MAJOR, 'T', n, 1, g_A32.data(), n, g_ipiv.data(), g_x32.data(), n);
            if (info == 0) {
                for (int i = 0; i < n; ++i) g_x64[i] = (double)g_x32[i];

                // Iterative refinement in float64
                for (int iter = 0; iter < 5; ++iter) {
                    std::memcpy(g_r64.data(), g_b64.data(), (size_t)n * sizeof(double));
                    cblas_dgemv(CblasRowMajor, CblasNoTrans, n, n,
                                -1.0, g_A64.data(), n, g_x64.data(), 1, 1.0, g_r64.data(), 1);
                    double r_norm2 = 0.0;
                    for (int i = 0; i < n; ++i) r_norm2 += g_r64[i] * g_r64[i];
                    if (std::sqrt(r_norm2) <= tol_res) {
                        solved = true;
                        break;
                    }
                    for (int i = 0; i < n; ++i) g_x32[i] = (float)g_r64[i];
                    LAPACKE_sgetrs(LAPACK_COL_MAJOR, 'T', n, 1, g_A32.data(), n, g_ipiv.data(), g_x32.data(), n);
                    for (int i = 0; i < n; ++i) g_x64[i] += (double)g_x32[i];
                }
                if (!solved) {
                    // Check one final time
                    std::memcpy(g_r64.data(), g_b64.data(), (size_t)n * sizeof(double));
                    cblas_dgemv(CblasRowMajor, CblasNoTrans, n, n,
                                -1.0, g_A64.data(), n, g_x64.data(), 1, 1.0, g_r64.data(), 1);
                    double r_norm2 = 0.0;
                    for (int i = 0; i < n; ++i) r_norm2 += g_r64[i] * g_r64[i];
                    if (std::sqrt(r_norm2) <= 1e-8 * (1.0 + std::sqrt(b_norm2))) {
                        solved = true;
                    }
                }
            }
        }
    }

    if (!solved) {
        // Fallback: exact float64 LU directly on row-major A64 as COL_MAJOR A^T
        std::memcpy(g_x64.data(), g_b64.data(), (size_t)n * sizeof(double));
        lapack_int info = LAPACKE_dgetrf(LAPACK_COL_MAJOR, n, n, g_A64.data(), n, g_ipiv.data());
        if (info != 0) {
            PyErr_SetString(PyExc_RuntimeError, "Singular matrix in dgetrf");
            return NULL;
        }
        LAPACKE_dgetrs(LAPACK_COL_MAJOR, 'T', n, 1, g_A64.data(), n, g_ipiv.data(), g_x64.data(), n);
    }

    PyObject* res = PyList_New(n);
    if (!res) return NULL;
    for (int i = 0; i < n; ++i) {
        PyList_SET_ITEM(res, i, PyFloat_FromDouble(g_x64[i]));
    }
    return res;
}

static PyMethodDef Methods[] = {
    {"solve_linear_system", solve_linear_system, METH_VARARGS, "Mixed-precision LU + float64 iterative refinement."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_linear_system_solver_ext",
    NULL,
    -1,
    Methods
};

PyMODINIT_FUNC PyInit__linear_system_solver_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
