#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Fortran LAPACK/BLAS prototypes */
extern void dgees_(
    const char *jobvs, const char *sort, void *select, const int *n,
    double *a, const int *lda, int *sdim, double *wr, double *wi,
    double *vs, const int *ldvs, double *work, const int *lwork,
    int *bwork, int *info
);

extern void dgemm_(
    const char *transa, const char *transb,
    const int *m, const int *n, const int *k,
    const double *alpha, const double *a, const int *lda,
    const double *b, const int *ldb,
    const double *beta, double *c, const int *ldc
);

static PyObject *k_A, *k_is_stable, *k_P;

static inline void solve_small_linear(int d, double *M, double *rhs) {
    /* Gaussian elimination with partial pivoting for d <= 4 */
    for (int i = 0; i < d; i++) {
        int piv = i;
        double maxv = fabs(M[i * d + i]);
        for (int r = i + 1; r < d; r++) {
            double v = fabs(M[r * d + i]);
            if (v > maxv) { maxv = v; piv = r; }
        }
        if (piv != i) {
            for (int c = i; c < d; c++) {
                double tmp = M[i * d + c];
                M[i * d + c] = M[piv * d + c];
                M[piv * d + c] = tmp;
            }
            double tmp = rhs[i]; rhs[i] = rhs[piv]; rhs[piv] = tmp;
        }
        double inv = 1.0 / M[i * d + i];
        for (int r = i + 1; r < d; r++) {
            double f = M[r * d + i] * inv;
            for (int c = i + 1; c < d; c++) {
                M[r * d + c] -= f * M[i * d + c];
            }
            rhs[r] -= f * rhs[i];
        }
    }
    for (int i = d - 1; i >= 0; i--) {
        double s = rhs[i];
        for (int c = i + 1; c < d; c++) s -= M[i * d + c] * rhs[c];
        rhs[i] = s / M[i * d + i];
    }
}

/*
 * Solve discrete Lyapunov equation: T^T Y T - Y = -I
 * where T (n x n, column-major) is upper quasi-triangular real Schur form
 * with all eigenvalues strictly inside the unit circle.
 * Result Y (n x n, column-major) is symmetric positive definite.
 */
static void solve_quasi_tri_dlyap(int n, const double *T, double *Y) {
    /* Find Schur block boundaries */
    int bstart[1024], bsize[1024];
    int *bs = (n <= 1024) ? bstart : (int *)malloc((size_t)n * sizeof(int));
    int *bz = (n <= 1024) ? bsize : (int *)malloc((size_t)n * sizeof(int));
    int nb = 0;
    for (int i = 0; i < n; ) {
        bs[nb] = i;
        if (i + 1 < n && T[(i + 1) + i * n] != 0.0) {
            bz[nb] = 2;
            i += 2;
        } else {
            bz[nb] = 1;
            i += 1;
        }
        nb++;
    }

    /* Mcol stores columns [j0 .. j0+sJ-1] of (Y * T) for rows 0..n-1 */
    double Mstack[2048];
    double *Mcol = (2 * n <= 2048) ? Mstack : (double *)malloc((size_t)(2 * n) * sizeof(double));
    memset(Y, 0, (size_t)n * (size_t)n * sizeof(double));

    for (int J = 0; J < nb; J++) {
        int j0 = bs[J], sJ = bz[J];
        for (int I = 0; I <= J; I++) {
            int i0 = bs[I], sI = bz[I];

            /* Compute W (sI x sJ) = sum_{q=0}^{j0-1} Y[i0..i0+sI-1, q] * T[q, j0..j0+sJ-1] */
            double W[4] = {0.0, 0.0, 0.0, 0.0}; /* row-major sI x sJ */
            for (int r = 0; r < sI; r++) {
                int ri = i0 + r;
                for (int c = 0; c < sJ; c++) {
                    const double *Tcol = T + (j0 + c) * n;
                    double sum = 0.0;
                    for (int q = 0; q < j0; q++) {
                        sum += Y[ri + q * n] * Tcol[q];
                    }
                    W[r * sJ + c] = sum;
                }
            }

            /* RHS R (sI x sJ) = -delta_{I,J} I - T_{I,I}^T W - sum_{p < i0} T_{p,I}^T Mcol[p, 0..sJ-1] */
            double R[4] = {0.0, 0.0, 0.0, 0.0};
            if (I == J) {
                for (int r = 0; r < sI; r++) R[r * sJ + r] = -1.0;
            }
            for (int r = 0; r < sI; r++) {
                const double *TcolI = T + (i0 + r) * n;
                for (int c = 0; c < sJ; c++) {
                    double s = 0.0;
                    for (int k = 0; k < sI; k++) {
                        s += TcolI[i0 + k] * W[k * sJ + c];
                    }
                    for (int p = 0; p < i0; p++) {
                        s += TcolI[p] * Mcol[p * sJ + c];
                    }
                    R[r * sJ + c] -= s;
                }
            }

            /* Solve T_{I,I}^T * X * T_{J,J} - X = R for X (sI x sJ) */
            double X[4];
            if (sI == 1 && sJ == 1) {
                double tii = T[i0 + i0 * n];
                double tjj = T[j0 + j0 * n];
                X[0] = R[0] / (tii * tjj - 1.0);
            } else {
                /* Form (sI*sJ) x (sI*sJ) Kronecker system:
                 * vec_row(T_I^T X T_J - X) = R
                 * For each (r, c): sum_{a, b} T_I[a, r] * T_J[b, c] * X[a, b] - X[r, c] = R[r, c]
                 */
                int d = sI * sJ;
                double Mat[16];
                double rhs[4];
                for (int r = 0; r < sI; r++) {
                    for (int c = 0; c < sJ; c++) {
                        int row = r * sJ + c;
                        rhs[row] = R[row];
                        for (int a = 0; a < sI; a++) {
                            double t_ar = T[(i0 + a) + (i0 + r) * n];
                            for (int b = 0; b < sJ; b++) {
                                double t_bc = T[(j0 + b) + (j0 + c) * n];
                                int col = a * sJ + b;
                                Mat[row * d + col] = t_ar * t_bc - ((row == col) ? 1.0 : 0.0);
                            }
                        }
                    }
                }
                solve_small_linear(d, Mat, rhs);
                for (int k = 0; k < d; k++) X[k] = rhs[k];
            }

            /* Store X into Y[i0..i0+sI-1, j0..j0+sJ-1] and symmetric transpose */
            for (int r = 0; r < sI; r++) {
                for (int c = 0; c < sJ; c++) {
                    double v = X[r * sJ + c];
                    Y[(i0 + r) + (j0 + c) * n] = v;
                    Y[(j0 + c) + (i0 + r) * n] = v;
                }
            }
            if (I == J && sI == 2) {
                double avg = 0.5 * (Y[i0 + (i0 + 1) * n] + Y[(i0 + 1) + i0 * n]);
                Y[i0 + (i0 + 1) * n] = avg;
                Y[(i0 + 1) + i0 * n] = avg;
            }

            /* Update Mcol[i0..i0+sI-1, 0..sJ-1] = W + X * T_{J,J} */
            for (int r = 0; r < sI; r++) {
                for (int c = 0; c < sJ; c++) {
                    double s = W[r * sJ + c];
                    for (int b = 0; b < sJ; b++) {
                        s += X[r * sJ + b] * T[(j0 + b) + (j0 + c) * n];
                    }
                    Mcol[(i0 + r) * sJ + c] = s;
                }
            }
        }
    }

    if (Mcol != Mstack) free(Mcol);
    if (bs != bstart) free(bs);
    if (bz != bsize) free(bz);
}

static PyObject *make_unstable(void) {
    PyObject *res = PyDict_New();
    PyDict_SetItem(res, k_is_stable, Py_False);
    PyDict_SetItem(res, k_P, Py_None);
    return res;
}

static PyObject *solve_lyap(PyObject *self, PyObject *problem) {
    PyObject *A_obj = PyDict_GetItem(problem, k_A);
    if (!A_obj) {
        PyErr_SetString(PyExc_KeyError, "Missing A");
        return NULL;
    }

    int is_list = PyList_CheckExact(A_obj);
    PyObject *seq = NULL;
    int n;
    if (is_list) {
        n = (int)PyList_GET_SIZE(A_obj);
    } else {
        seq = PySequence_Fast(A_obj, "A must be sequence");
        if (!seq) return NULL;
        n = (int)PySequence_Fast_GET_SIZE(seq);
    }

    if (n == 0) {
        Py_XDECREF(seq);
        PyObject *res = PyDict_New();
        PyDict_SetItem(res, k_is_stable, Py_True);
        PyObject *empty = PyList_New(0);
        PyDict_SetItem(res, k_P, empty); Py_DECREF(empty);
        return res;
    }

    size_t nn = (size_t)n * (size_t)n;
    double stack_buf[4096];
    /* Need A(nn), Z(nn), Y(nn), tmp(nn), wr(n), wi(n), work(lwork) */
    int lwork = (n > 32) ? (64 * n) : (32 * n + 64);
    size_t total = 4 * nn + 2 * (size_t)n + (size_t)lwork;
    double *buf = (total <= 4096) ? stack_buf : (double *)malloc(total * sizeof(double));
    if (!buf) {
        Py_XDECREF(seq);
        return PyErr_NoMemory();
    }

    double *A = buf;
    double *Z = A + nn;
    double *Y = Z + nn;
    double *tmp = Y + nn;
    double *wr = tmp + nn;
    double *wi = wr + n;
    double *work = wi + n;

    /* Read A into column-major order: A[row + col*n] */
    if (is_list) {
        for (int i = 0; i < n; i++) {
            PyObject *row = PyList_GET_ITEM(A_obj, i);
            if (PyList_CheckExact(row)) {
                for (int j = 0; j < n; j++) {
                    PyObject *v = PyList_GET_ITEM(row, j);
                    A[i + j * n] = PyFloat_CheckExact(v) ? PyFloat_AS_DOUBLE(v) : PyFloat_AsDouble(v);
                }
            } else {
                PyObject *rseq = PySequence_Fast(row, "row");
                PyObject **items = PySequence_Fast_ITEMS(rseq);
                for (int j = 0; j < n; j++) {
                    A[i + j * n] = PyFloat_AsDouble(items[j]);
                }
                Py_DECREF(rseq);
            }
        }
    } else {
        PyObject **rows = PySequence_Fast_ITEMS(seq);
        for (int i = 0; i < n; i++) {
            PyObject *rseq = PySequence_Fast(rows[i], "row");
            PyObject **items = PySequence_Fast_ITEMS(rseq);
            for (int j = 0; j < n; j++) {
                A[i + j * n] = PyFloat_AsDouble(items[j]);
            }
            Py_DECREF(rseq);
        }
        Py_DECREF(seq);
    }

    if (n == 1) {
        double a = A[0];
        double r2 = a * a;
        if (buf != stack_buf) free(buf);
        if (r2 >= 1.0 - 1e-12) return make_unstable();
        PyObject *row0 = PyList_New(1);
        PyList_SET_ITEM(row0, 0, PyFloat_FromDouble(1.0 / (1.0 - r2)));
        PyObject *P = PyList_New(1);
        PyList_SET_ITEM(P, 0, row0);
        PyObject *res = PyDict_New();
        PyDict_SetItem(res, k_is_stable, Py_True);
        PyDict_SetItem(res, k_P, P); Py_DECREF(P);
        return res;
    }

    /* Real Schur decomposition: A = Z * T * Z^T */
    char jobvs = 'V', sort = 'N';
    int sdim = 0, info = 0;
    dgees_(&jobvs, &sort, NULL, &n, A, &n, &sdim, wr, wi, Z, &n, work, &lwork, NULL, &info);
    if (info != 0) {
        if (buf != stack_buf) free(buf);
        return make_unstable();
    }

    /* Check spectral radius < 1 */
    double max_r2 = 0.0;
    for (int i = 0; i < n; i++) {
        double r2 = wr[i] * wr[i] + wi[i] * wi[i];
        if (r2 > max_r2) max_r2 = r2;
    }
    if (max_r2 >= 1.0 - 1e-12) {
        if (buf != stack_buf) free(buf);
        return make_unstable();
    }

    /* Solve T^T Y T - Y = -I */
    solve_quasi_tri_dlyap(n, A, Y);

    /* Compute P = Z * Y * Z^T (column-major) */
    char transN = 'N', transT = 'T';
    double one = 1.0, zero = 0.0;
    dgemm_(&transN, &transN, &n, &n, &n, &one, Z, &n, Y, &n, &zero, tmp, &n);
    dgemm_(&transN, &transT, &n, &n, &n, &one, tmp, &n, Z, &n, &zero, Y, &n);

    /* Symmetrize Y and build Python list[list[float]] */
    PyObject *Plist = PyList_New(n);
    for (int i = 0; i < n; i++) {
        PyObject *row = PyList_New(n);
        for (int j = 0; j < n; j++) {
            double v = 0.5 * (Y[i + j * n] + Y[j + i * n]);
            PyList_SET_ITEM(row, j, PyFloat_FromDouble(v));
        }
        PyList_SET_ITEM(Plist, i, row);
    }

    if (buf != stack_buf) free(buf);

    PyObject *res = PyDict_New();
    PyDict_SetItem(res, k_is_stable, Py_True);
    PyDict_SetItem(res, k_P, Plist); Py_DECREF(Plist);
    return res;
}

static PyMethodDef methods[] = {
    {"solve", solve_lyap, METH_O, "Solve discrete Lyapunov stability via Schur + Bartels-Stewart"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_lyap_ext", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__lyap_ext(void) {
    PyObject *m = PyModule_Create(&moduledef);
    if (!m) return NULL;
    k_A = PyUnicode_InternFromString("A");
    k_is_stable = PyUnicode_InternFromString("is_stable");
    k_P = PyUnicode_InternFromString("P");
    return m;
}
