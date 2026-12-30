#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <openblas/cblas.h>
#include <openblas/lapacke.h>
#include <vector>
#include <cmath>
#include <cstring>

static bool parse_2d_list(PyObject* obj, std::vector<double>& out, int& rows, int& cols) {
    PyObject* seq = PySequence_Fast(obj, "expected 2D sequence");
    if (!seq) return false;
    rows = (int)PySequence_Fast_GET_SIZE(seq);
    if (rows == 0) {
        cols = 0;
        Py_DECREF(seq);
        return true;
    }
    PyObject** r_items = PySequence_Fast_ITEMS(seq);
    PyObject* row0 = PySequence_Fast(r_items[0], "expected row sequence");
    if (!row0) { Py_DECREF(seq); return false; }
    cols = (int)PySequence_Fast_GET_SIZE(row0);
    out.resize((size_t)rows * cols);
    PyObject** c0 = PySequence_Fast_ITEMS(row0);
    for (int j = 0; j < cols; ++j) {
        out[j] = PyFloat_CheckExact(c0[j]) ? PyFloat_AS_DOUBLE(c0[j]) : PyFloat_AsDouble(c0[j]);
    }
    Py_DECREF(row0);
    for (int i = 1; i < rows; ++i) {
        PyObject* r = PySequence_Fast(r_items[i], "expected row sequence");
        if (!r) { Py_DECREF(seq); return false; }
        PyObject** ci = PySequence_Fast_ITEMS(r);
        double* dst = out.data() + (size_t)i * cols;
        for (int j = 0; j < cols; ++j) {
            dst[j] = PyFloat_CheckExact(ci[j]) ? PyFloat_AS_DOUBLE(ci[j]) : PyFloat_AsDouble(ci[j]);
        }
        Py_DECREF(r);
    }
    Py_DECREF(seq);
    return !PyErr_Occurred();
}

static bool parse_1d_list(PyObject* obj, std::vector<double>& out, int& n) {
    PyObject* seq = PySequence_Fast(obj, "expected 1D sequence");
    if (!seq) return false;
    n = (int)PySequence_Fast_GET_SIZE(seq);
    out.resize(n);
    PyObject** items = PySequence_Fast_ITEMS(seq);
    for (int i = 0; i < n; ++i) {
        out[i] = PyFloat_CheckExact(items[i]) ? PyFloat_AS_DOUBLE(items[i]) : PyFloat_AsDouble(items[i]);
    }
    Py_DECREF(seq);
    return !PyErr_Occurred();
}

static PyObject* to_2d_list(const double* data, int rows, int cols) {
    PyObject* outer = PyList_New(rows);
    if (!outer) return NULL;
    for (int i = 0; i < rows; ++i) {
        PyObject* inner = PyList_New(cols);
        if (!inner) { Py_DECREF(outer); return NULL; }
        const double* src = data + (size_t)i * cols;
        for (int j = 0; j < cols; ++j) {
            PyList_SET_ITEM(inner, j, PyFloat_FromDouble(src[j]));
        }
        PyList_SET_ITEM(outer, i, inner);
    }
    return outer;
}

static PyObject* solve_kalman(PyObject* self, PyObject* args) {
    PyObject *A_obj, *B_obj, *C_obj, *y_obj, *x0_obj;
    double tau;
    if (!PyArg_ParseTuple(args, "OOOOOd", &A_obj, &B_obj, &C_obj, &y_obj, &x0_obj, &tau)) {
        return NULL;
    }

    std::vector<double> A, B, C, y, x0;
    int n1, n, nb, p, m, nc, N, my, nx0;
    if (!parse_2d_list(A_obj, A, n1, n)) return NULL;
    if (!parse_2d_list(B_obj, B, nb, p)) return NULL;
    if (!parse_2d_list(C_obj, C, m, nc)) return NULL;
    if (!parse_2d_list(y_obj, y, N, my)) return NULL;
    if (!parse_1d_list(x0_obj, x0, nx0)) return NULL;

    // Precompute Qc = tau * C^T * C (n x n)
    std::vector<double> Qc((size_t)n * n, 0.0);
    if (m > 0 && tau != 0.0) {
        cblas_dsyrk(CblasRowMajor, CblasUpper, CblasTrans, n, m, tau, C.data(), n, 0.0, Qc.data(), n);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < i; ++j)
                Qc[(size_t)i * n + j] = Qc[(size_t)j * n + i];
    }

    // Store K_t (p x n) and d_t (p) for t = 0..N-1
    std::vector<double> K_all((size_t)N * p * n, 0.0);
    std::vector<double> d_all((size_t)N * p, 0.0);

    // Riccati recursion backward from t = N-1 down to 0
    // P_{N} = 0, g_{N} = 0
    std::vector<double> P((size_t)n * n, 0.0);
    std::vector<double> g(n, 0.0);
    std::vector<double> PA((size_t)n * n);
    std::vector<double> PB((size_t)n * p);
    std::vector<double> M((size_t)p * p);
    std::vector<double> BtPA((size_t)p * n);
    std::vector<double> Btg(p);
    std::vector<double> AtPA((size_t)n * n);
    std::vector<double> P_new((size_t)n * n);
    std::vector<double> g_new(n);

    // Precompute tau * C^T * y_t for all t: Yc = tau * y * C  (N x n), since (C^T y_t)^T = y_t^T C
    std::vector<double> Yc((size_t)N * n, 0.0);
    if (N > 0 && m > 0 && tau != 0.0) {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, n, m,
                    tau, y.data(), m, C.data(), n, 0.0, Yc.data(), n);
    }

    // At t = N-1: P_N = 0, g_N = 0 => K_{N-1} = 0, d_{N-1} = 0, P_{N-1} = Qc, g_{N-1} = Yc[N-1]
    if (N > 0) {
        std::memcpy(P.data(), Qc.data(), (size_t)n * n * sizeof(double));
        std::memcpy(g.data(), Yc.data() + (size_t)(N - 1) * n, (size_t)n * sizeof(double));
    }

    for (int t = N - 2; t >= 0; --t) {
        // PA = P * A (n x n)
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n,
                    1.0, P.data(), n, A.data(), n, 0.0, PA.data(), n);
        // PB = P * B (n x p)
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, p, n,
                    1.0, P.data(), n, B.data(), p, 0.0, PB.data(), p);
        // M = I_p + B^T * PB (p x p)
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, p, p, n,
                    1.0, B.data(), p, PB.data(), p, 0.0, M.data(), p);
        for (int i = 0; i < p; ++i) M[(size_t)i * p + i] += 1.0;

        // BtPA = B^T * PA (p x n)
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, p, n, n,
                    1.0, B.data(), p, PA.data(), n, 0.0, BtPA.data(), n);

        // Btg = B^T * g (p)
        cblas_dgemv(CblasRowMajor, CblasTrans, n, p, 1.0, B.data(), p, g.data(), 1, 0.0, Btg.data(), 1);

        // Cholesky factor M = L * L^T (upper/lower via LAPACKE_dpotrf)
        lapack_int info = LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'L', p, M.data(), p);
        if (info != 0) {
            PyErr_SetString(PyExc_RuntimeError, "Cholesky failed in Riccati");
            return NULL;
        }

        // Solve M * X = -BtPA -> K_t (p x n), and M * d_t = Btg -> d_t (p)
        double* Kt = K_all.data() + (size_t)t * p * n;
        double* dt = d_all.data() + (size_t)t * p;
        for (int i = 0; i < p * n; ++i) Kt[i] = -BtPA[i];
        std::memcpy(dt, Btg.data(), (size_t)p * sizeof(double));

        LAPACKE_dpotrs(LAPACK_ROW_MAJOR, 'L', p, n, M.data(), p, Kt, n);
        LAPACKE_dpotrs(LAPACK_ROW_MAJOR, 'L', p, 1, M.data(), p, dt, 1);

        // P_new = Qc + A^T * PA + BtPA^T * Kt
        // (since Kt = -M^{-1} BtPA, BtPA^T * Kt = -A^T P B M^{-1} B^T P A)
        std::memcpy(P_new.data(), Qc.data(), (size_t)n * n * sizeof(double));
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, n, n, n,
                    1.0, A.data(), n, PA.data(), n, 1.0, P_new.data(), n);
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, n, n, p,
                    1.0, BtPA.data(), n, Kt, n, 1.0, P_new.data(), n);
        // Symmetrize P_new
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < i; ++j) {
                double v = 0.5 * (P_new[(size_t)i * n + j] + P_new[(size_t)j * n + i]);
                P_new[(size_t)i * n + j] = v;
                P_new[(size_t)j * n + i] = v;
            }
        }

        // g_new = Yc[t] + A^T * g + Kt^T * Btg
        // Wait: (A + B K)^T g = A^T g + K^T (B^T g) = A^T g + Kt^T * Btg!
        std::memcpy(g_new.data(), Yc.data() + (size_t)t * n, (size_t)n * sizeof(double));
        cblas_dgemv(CblasRowMajor, CblasTrans, n, n, 1.0, A.data(), n, g.data(), 1, 1.0, g_new.data(), 1);
        cblas_dgemv(CblasRowMajor, CblasTrans, p, n, 1.0, Kt, n, Btg.data(), 1, 1.0, g_new.data(), 1);

        P.swap(P_new);
        g.swap(g_new);
    }

    // Forward rollout
    std::vector<double> x_hat((size_t)(N + 1) * n);
    std::vector<double> w_hat((size_t)N * p);
    std::vector<double> v_hat((size_t)N * m);

    std::memcpy(x_hat.data(), x0.data(), (size_t)n * sizeof(double));
    for (int t = 0; t < N; ++t) {
        const double* xt = x_hat.data() + (size_t)t * n;
        double* wt = w_hat.data() + (size_t)t * p;
        double* vt = v_hat.data() + (size_t)t * m;
        double* xnext = x_hat.data() + (size_t)(t + 1) * n;

        // w_t = K_t * x_t + d_t
        const double* Kt = K_all.data() + (size_t)t * p * n;
        const double* dt = d_all.data() + (size_t)t * p;
        std::memcpy(wt, dt, (size_t)p * sizeof(double));
        if (t < N - 1) {
            cblas_dgemv(CblasRowMajor, CblasNoTrans, p, n, 1.0, Kt, n, xt, 1, 1.0, wt, 1);
        }

        // v_t = y_t - C * x_t
        std::memcpy(vt, y.data() + (size_t)t * m, (size_t)m * sizeof(double));
        if (m > 0) {
            cblas_dgemv(CblasRowMajor, CblasNoTrans, m, n, -1.0, C.data(), n, xt, 1, 1.0, vt, 1);
        }

        // x_{t+1} = A * x_t + B * w_t
        cblas_dgemv(CblasRowMajor, CblasNoTrans, n, n, 1.0, A.data(), n, xt, 1, 0.0, xnext, 1);
        if (t < N - 1 && p > 0) {
            cblas_dgemv(CblasRowMajor, CblasNoTrans, n, p, 1.0, B.data(), p, wt, 1, 1.0, xnext, 1);
        }
    }

    PyObject* x_list = to_2d_list(x_hat.data(), N + 1, n);
    PyObject* w_list = to_2d_list(w_hat.data(), N, p);
    PyObject* v_list = to_2d_list(v_hat.data(), N, m);
    if (!x_list || !w_list || !v_list) {
        Py_XDECREF(x_list); Py_XDECREF(w_list); Py_XDECREF(v_list);
        return NULL;
    }

    PyObject* dict = PyDict_New();
    PyDict_SetItemString(dict, "x_hat", x_list);
    PyDict_SetItemString(dict, "w_hat", w_list);
    PyDict_SetItemString(dict, "v_hat", v_list);
    Py_DECREF(x_list);
    Py_DECREF(w_list);
    Py_DECREF(v_list);
    return dict;
}

static PyMethodDef Methods[] = {
    {"solve_kalman", solve_kalman, METH_VARARGS, "Exact Riccati smoother."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_kalman_filter_ext",
    NULL,
    -1,
    Methods
};

PyMODINIT_FUNC PyInit__kalman_filter_ext(void) {
    return PyModule_Create(&moduledef);
}
