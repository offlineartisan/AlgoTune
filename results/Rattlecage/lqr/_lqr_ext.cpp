#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cblas.h>

extern "C" {
void dpotrf_(const char* uplo, const int* n, double* a, const int* lda, int* info);
}

// Compute backward Riccati feedback gains K[T-1], K[T-2], ..., stopping early when S converges to DARE.
// Returns 3D numpy array K_rev of shape (steps_done, m, n) where K_rev[k] = K[T - 1 - k],
// and for all t < T - steps_done, K[t] = K_rev[steps_done - 1].
static PyObject* compute_lqr_gains(PyObject* self, PyObject* args) {
    PyObject *A_obj, *B_obj, *Q_obj, *R_obj, *P_obj;
    int T;
    if (!PyArg_ParseTuple(args, "OOOOOi", &A_obj, &B_obj, &Q_obj, &R_obj, &P_obj, &T)) {
        return nullptr;
    }

    PyArrayObject* A_arr = (PyArrayObject*)PyArray_FROM_OTF(A_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    PyArrayObject* B_arr = (PyArrayObject*)PyArray_FROM_OTF(B_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    PyArrayObject* Q_arr = (PyArrayObject*)PyArray_FROM_OTF(Q_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    PyArrayObject* R_arr = (PyArrayObject*)PyArray_FROM_OTF(R_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    PyArrayObject* P_arr = (PyArrayObject*)PyArray_FROM_OTF(P_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);

    if (!A_arr || !B_arr || !Q_arr || !R_arr || !P_arr) {
        Py_XDECREF(A_arr); Py_XDECREF(B_arr); Py_XDECREF(Q_arr);
        Py_XDECREF(R_arr); Py_XDECREF(P_arr);
        return nullptr;
    }

    int n = (int)PyArray_DIM(B_arr, 0);
    int m = (int)PyArray_DIM(B_arr, 1);

    const double* A = (const double*)PyArray_DATA(A_arr);
    const double* B = (const double*)PyArray_DATA(B_arr);
    const double* Q = (const double*)PyArray_DATA(Q_arr);
    const double* R = (const double*)PyArray_DATA(R_arr);
    const double* P = (const double*)PyArray_DATA(P_arr);

    // Pre-factor R = U_R^T U_R for fast K^T R K
    std::vector<double> R_chol((size_t)m * m);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j)
            R_chol[(size_t)i * m + j] = 0.5 * (R[(size_t)i * m + j] + R[(size_t)j * m + i]);
    int r_info = 0;
    dpotrf_("L", &m, R_chol.data(), &m, &r_info);
    bool r_is_spd = (r_info == 0);

    std::vector<double> S((size_t)n * n);
    std::vector<double> S_new((size_t)n * n);
    std::vector<double> SB((size_t)n * m);
    std::vector<double> M1((size_t)m * m);
    std::vector<double> RK((size_t)m * n);
    std::vector<double> Acl((size_t)n * n);
    std::vector<double> SAcl((size_t)n * n);
    std::vector<double> K_store;
    K_store.reserve((size_t)std::min(T, 32) * m * n);

    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            S[(size_t)i * n + j] = 0.5 * (P[(size_t)i * n + j] + P[(size_t)j * n + i]);

    int steps_done = 0;
    bool failed = false;

    for (int t = T - 1; t >= 0; --t) {
        // SB = S @ B  (n x m) - dgemm is faster than dsymm on OpenBLAS for small/medium n
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, m, n, 1.0, S.data(), n, B, m, 0.0, SB.data(), m);

        // M1 = R + B^T @ SB
        std::memcpy(M1.data(), R, (size_t)m * m * sizeof(double));
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, m, m, n, 1.0, B, m, SB.data(), m, 1.0, M1.data(), m);
        for (int i = 0; i < m; ++i) {
            for (int j = i + 1; j < m; ++j) {
                double avg = 0.5 * (M1[(size_t)i * m + j] + M1[(size_t)j * m + i]);
                M1[(size_t)i * m + j] = avg;
                M1[(size_t)j * m + i] = avg;
            }
        }

        // Kt = M2 = SB^T @ A
        size_t offset = K_store.size();
        K_store.resize(offset + (size_t)m * n);
        double* Kt = K_store.data() + offset;
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, m, n, n, 1.0, SB.data(), m, A, n, 0.0, Kt, n);

        // Solve M1 * Kt = M2 via Cholesky
        int info = 0;
        dpotrf_("L", &m, M1.data(), &m, &info);
        if (info != 0) { failed = true; break; }
        cblas_dtrsm(CblasRowMajor, CblasLeft, CblasUpper, CblasTrans, CblasNonUnit,
                    m, n, 1.0, M1.data(), m, Kt, n);
        cblas_dtrsm(CblasRowMajor, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit,
                    m, n, 1.0, M1.data(), m, Kt, n);

        ++steps_done;
        if (t == 0) break;

        // Joseph form: S_new = Q + K^T R K + Acl^T S Acl
        std::memcpy(Acl.data(), A, (size_t)n * n * sizeof(double));
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, m, -1.0, B, m, Kt, n, 1.0, Acl.data(), n);

        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, S.data(), n, Acl.data(), n, 0.0, SAcl.data(), n);

        std::memcpy(S_new.data(), Q, (size_t)n * n * sizeof(double));
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, n, n, n, 1.0, Acl.data(), n, SAcl.data(), n, 1.0, S_new.data(), n);

        if (r_is_spd) {
            std::memcpy(RK.data(), Kt, (size_t)m * n * sizeof(double));
            cblas_dtrmm(CblasRowMajor, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit,
                        m, n, 1.0, R_chol.data(), m, RK.data(), n);
            for (int i = 0; i < n; ++i)
                for (int j = i + 1; j < n; ++j)
                    S_new[(size_t)i * n + j] = 0.5 * (S_new[(size_t)i * n + j] + S_new[(size_t)j * n + i]);
            cblas_dsyrk(CblasRowMajor, CblasUpper, CblasTrans, n, m, 1.0, RK.data(), n, 1.0, S_new.data(), n);
        } else {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, m, 1.0, R, m, Kt, n, 0.0, RK.data(), n);
            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, n, n, m, 1.0, Kt, n, RK.data(), n, 1.0, S_new.data(), n);
            for (int i = 0; i < n; ++i)
                for (int j = i + 1; j < n; ++j)
                    S_new[(size_t)i * n + j] = 0.5 * (S_new[(size_t)i * n + j] + S_new[(size_t)j * n + i]);
        }

        double max_diff = 0.0, max_val = 0.0;
        for (int i = 0; i < n; ++i) {
            double v_ii = S_new[(size_t)i * n + i];
            double d_ii = std::fabs(v_ii - S[(size_t)i * n + i]);
            if (d_ii > max_diff) max_diff = d_ii;
            if (std::fabs(v_ii) > max_val) max_val = std::fabs(v_ii);
            for (int j = i + 1; j < n; ++j) {
                double val = S_new[(size_t)i * n + j];
                S_new[(size_t)j * n + i] = val;
                double d = std::fabs(val - S[(size_t)i * n + j]);
                double av = std::fabs(val);
                if (d > max_diff) max_diff = d;
                if (av > max_val) max_val = av;
            }
        }

        S.swap(S_new);
        if (max_diff <= 1e-10 * (max_val + 1.0)) {
            break;
        }
    }

    Py_DECREF(A_arr); Py_DECREF(B_arr); Py_DECREF(Q_arr);
    Py_DECREF(R_arr); Py_DECREF(P_arr);

    if (failed) Py_RETURN_NONE;

    npy_intp dims[3] = {steps_done, m, n};
    PyArrayObject* K_arr = (PyArrayObject*)PyArray_SimpleNew(3, dims, NPY_DOUBLE);
    if (!K_arr) return nullptr;
    std::memcpy(PyArray_DATA(K_arr), K_store.data(), K_store.size() * sizeof(double));
    return (PyObject*)K_arr;
}

static PyMethodDef Methods[] = {
    {"compute_lqr_gains", compute_lqr_gains, METH_VARARGS, "Fast Joseph-form Riccati gains with early DARE convergence"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_lqr_ext", nullptr, -1, Methods
};

PyMODINIT_FUNC PyInit__lqr_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
