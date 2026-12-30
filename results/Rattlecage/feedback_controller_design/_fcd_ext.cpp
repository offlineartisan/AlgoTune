#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>

extern "C" {
void dgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k,
            const double *alpha, const double *a, const int *lda,
            const double *b, const int *ldb, const double *beta, double *c, const int *ldc);
void dsyrk_(const char *uplo, const char *trans, const int *n, const int *k,
            const double *alpha, const double *a, const int *lda,
            const double *beta, double *c, const int *ldc);
void dgetrf_(const int *m, const int *n, double *a, const int *lda, int *ipiv, int *info);
void dgetrs_(const char *trans, const int *n, const int *nrhs, const double *a, const int *lda,
             const int *ipiv, double *b, const int *ldb, int *info);
void dpotrf_(const char *uplo, const int *n, double *a, const int *lda, int *info);
void dpotrs_(const char *uplo, const int *n, const int *nrhs, const double *a, const int *lda,
             double *b, const int *ldb, int *info);
}

static bool parse_2d_colmajor(PyObject *obj, int &rows, int &cols, std::vector<double> &out) {
    if (PyArray_Check(obj)) {
        PyArrayObject *arr = (PyArrayObject *)PyArray_FROM_OTF(obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
        if (!arr) return false;
        if (PyArray_NDIM(arr) != 2) { Py_DECREF(arr); return false; }
        rows = (int)PyArray_DIM(arr, 0);
        cols = (int)PyArray_DIM(arr, 1);
        out.resize((size_t)rows * cols);
        const double *src = (const double *)PyArray_DATA(arr);
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j)
                out[(size_t)j * rows + i] = src[(size_t)i * cols + j];
        Py_DECREF(arr);
        return true;
    }
    if (!PyList_Check(obj)) return false;
    rows = (int)PyList_GET_SIZE(obj);
    if (rows == 0) { cols = 0; out.clear(); return true; }
    PyObject *row0 = PyList_GET_ITEM(obj, 0);
    if (!PyList_Check(row0)) return false;
    cols = (int)PyList_GET_SIZE(row0);
    out.resize((size_t)rows * cols);
    for (int i = 0; i < rows; ++i) {
        PyObject *row = PyList_GET_ITEM(obj, i);
        for (int j = 0; j < cols; ++j) {
            out[(size_t)j * rows + i] = PyFloat_AsDouble(PyList_GET_ITEM(row, j));
        }
    }
    return !PyErr_Occurred();
}

static PyObject *solve_fcd(PyObject *self, PyObject *args) {
    PyObject *A_obj, *B_obj;
    if (!PyArg_ParseTuple(args, "OO", &A_obj, &B_obj)) return NULL;

    int n = 0, n2 = 0, nb = 0, m = 0;
    std::vector<double> A, B;
    if (!parse_2d_colmajor(A_obj, n, n2, A) || !parse_2d_colmajor(B_obj, nb, m, B) ||
        n != n2 || nb != n || n == 0 || m == 0) {
        Py_RETURN_NONE;
    }

    const size_t nn = (size_t)n * n;
    const size_t nm = (size_t)n * m;
    const size_t mm = (size_t)m * m;

    // Structure-preserving Doubling Algorithm (SDA) for DARE with Q = I, R = I
    std::vector<double> Ak = A;
    std::vector<double> Gk(nn, 0.0), Hk(nn, 0.0);
    std::vector<double> M(nn), X(nn), Y(nn), T(nn), Anext(nn), Gnext(nn), Hnext(nn);
    std::vector<int> ipiv(n);

    // G0 = B * B^T
    double one = 1.0, zero = 0.0, neg_one = -1.0;
    char N_ch = 'N', T_ch = 'T', U_ch = 'U';
    dsyrk_(&U_ch, &N_ch, &n, &m, &one, B.data(), &n, &zero, Gk.data(), &n);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < j; ++i) Gk[(size_t)i * n + j] = Gk[(size_t)j * n + i];
        Hk[(size_t)j * n + j] = 1.0;
    }

    bool converged = false;
    for (int it = 0; it < 40; ++it) {
        // M = I + Gk * Hk
        dgemm_(&N_ch, &N_ch, &n, &n, &n, &one, Gk.data(), &n, Hk.data(), &n, &zero, M.data(), &n);
        for (int i = 0; i < n; ++i) M[(size_t)i * n + i] += 1.0;

        int info = 0;
        dgetrf_(&n, &n, M.data(), &n, ipiv.data(), &info);
        if (info != 0) break;

        // X = M^{-1} * Ak, Y = M^{-1} * Gk
        X = Ak;
        dgetrs_(&N_ch, &n, &n, M.data(), &n, ipiv.data(), X.data(), &n, &info);
        if (info != 0) break;

        Y = Gk;
        dgetrs_(&N_ch, &n, &n, M.data(), &n, ipiv.data(), Y.data(), &n, &info);
        if (info != 0) break;

        // Anext = Ak * X
        dgemm_(&N_ch, &N_ch, &n, &n, &n, &one, Ak.data(), &n, X.data(), &n, &zero, Anext.data(), &n);

        // T = Ak * Y, Gnext = Gk + T * Ak^T
        dgemm_(&N_ch, &N_ch, &n, &n, &n, &one, Ak.data(), &n, Y.data(), &n, &zero, T.data(), &n);
        Gnext = Gk;
        dgemm_(&N_ch, &T_ch, &n, &n, &n, &one, T.data(), &n, Ak.data(), &n, &one, Gnext.data(), &n);

        // T = Hk * X, Hnext = Hk + Ak^T * T
        dgemm_(&N_ch, &N_ch, &n, &n, &n, &one, Hk.data(), &n, X.data(), &n, &zero, T.data(), &n);
        Hnext = Hk;
        dgemm_(&T_ch, &N_ch, &n, &n, &n, &one, Ak.data(), &n, T.data(), &n, &one, Hnext.data(), &n);

        // Symmetrize Gnext and Hnext, check convergence and finiteness
        double max_diff = 0.0, max_h = 0.0, max_a = 0.0;
        bool bad = false;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i <= j; ++i) {
                size_t idx1 = (size_t)j * n + i;
                size_t idx2 = (size_t)i * n + j;
                double gs = 0.5 * (Gnext[idx1] + Gnext[idx2]);
                double hs = 0.5 * (Hnext[idx1] + Hnext[idx2]);
                Gnext[idx1] = Gnext[idx2] = gs;
                Hnext[idx1] = Hnext[idx2] = hs;
                double d = std::fabs(hs - Hk[idx1]);
                if (d > max_diff) max_diff = d;
                double ah = std::fabs(hs);
                if (ah > max_h) max_h = ah;
                if (!std::isfinite(hs) || !std::isfinite(gs)) bad = true;
            }
        }
        for (size_t k = 0; k < nn; ++k) {
            double aa = std::fabs(Anext[k]);
            if (aa > max_a) max_a = aa;
            if (!std::isfinite(aa)) bad = true;
        }
        if (bad || max_h > 1e14) break;

        Ak.swap(Anext);
        Gk.swap(Gnext);
        Hk.swap(Hnext);

        if (max_diff <= 1e-10 * (1.0 + max_h) || max_a < 1e-9) {
            converged = true;
            break;
        }
    }

    if (!converged) Py_RETURN_NONE;

    // P = Hk (already symmetric!)
    // Compute BtP = B^T * P (m x n)
    std::vector<double> BtP(nm);
    dgemm_(&T_ch, &N_ch, &m, &n, &n, &one, B.data(), &n, Hk.data(), &n, &zero, BtP.data(), &m);

    // S_B = I_m + BtP * B (m x m)
    std::vector<double> SB(mm, 0.0);
    dgemm_(&N_ch, &N_ch, &m, &m, &n, &one, BtP.data(), &m, B.data(), &n, &zero, SB.data(), &m);
    for (int i = 0; i < m; ++i) {
        SB[(size_t)i * m + i] += 1.0;
        for (int j = 0; j < i; ++j) {
            double v = 0.5 * (SB[(size_t)j * m + i] + SB[(size_t)i * m + j]);
            SB[(size_t)j * m + i] = SB[(size_t)i * m + j] = v;
        }
    }

    // K = -S_B^{-1} * (BtP * A) (m x n)
    std::vector<double> K(nm);
    dgemm_(&N_ch, &N_ch, &m, &n, &n, &neg_one, BtP.data(), &m, A.data(), &n, &zero, K.data(), &m);

    int info = 0;
    dpotrf_(&U_ch, &m, SB.data(), &m, &info);
    if (info != 0) Py_RETURN_NONE;
    dpotrs_(&U_ch, &m, &n, SB.data(), &m, K.data(), &m, &info);
    if (info != 0) Py_RETURN_NONE;

    // Fast Cholesky certificate: verify P - 1e-7 I > 0 and P - Acl^T P Acl - 1e-7 I > 0
    // (guarantees P SPD, S = Acl^T P Acl - P < 0, and spectral radius(Acl) < 1!)
    M = Hk;
    for (int i = 0; i < n; ++i) M[(size_t)i * n + i] -= 1e-7;
    dpotrf_(&U_ch, &n, M.data(), &n, &info);
    if (info != 0) Py_RETURN_NONE;

    // Acl = A + B * K
    std::vector<double> Acl = A;
    dgemm_(&N_ch, &N_ch, &n, &n, &m, &one, B.data(), &n, K.data(), &m, &one, Acl.data(), &n);

    // T = P * Acl, Qlyap = P - Acl^T * T - 1e-7 I
    dgemm_(&N_ch, &N_ch, &n, &n, &n, &one, Hk.data(), &n, Acl.data(), &n, &zero, T.data(), &n);
    M = Hk;
    dgemm_(&T_ch, &N_ch, &n, &n, &n, &neg_one, Acl.data(), &n, T.data(), &n, &one, M.data(), &n);
    for (int i = 0; i < n; ++i) M[(size_t)i * n + i] -= 1e-7;
    dpotrf_(&U_ch, &n, M.data(), &n, &info);
    if (info != 0) Py_RETURN_NONE;

    // Build numpy C-contiguous outputs for K (m x n) and P (n x n)
    npy_intp k_dims[2] = {m, n};
    npy_intp p_dims[2] = {n, n};
    PyObject *K_arr = PyArray_EMPTY(2, k_dims, NPY_DOUBLE, 0);
    PyObject *P_arr = PyArray_EMPTY(2, p_dims, NPY_DOUBLE, 0);
    if (!K_arr || !P_arr) {
        Py_XDECREF(K_arr);
        Py_XDECREF(P_arr);
        return NULL;
    }

    double *k_dst = (double *)PyArray_DATA((PyArrayObject *)K_arr);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
            k_dst[(size_t)i * n + j] = K[(size_t)j * m + i];

    double *p_dst = (double *)PyArray_DATA((PyArrayObject *)P_arr);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            p_dst[(size_t)i * n + j] = Hk[(size_t)j * n + i];

    PyObject *res = PyTuple_New(2);
    PyTuple_SET_ITEM(res, 0, K_arr);
    PyTuple_SET_ITEM(res, 1, P_arr);
    return res;
}

static PyMethodDef FcdMethods[] = {
    {"solve_fcd", solve_fcd, METH_VARARGS, "Fast SDA DARE feedback controller design."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef fcdmodule = {
    PyModuleDef_HEAD_INIT,
    "_fcd_ext",
    NULL,
    -1,
    FcdMethods
};

PyMODINIT_FUNC PyInit__fcd_ext(void) {
    import_array();
    return PyModule_Create(&fcdmodule);
}
