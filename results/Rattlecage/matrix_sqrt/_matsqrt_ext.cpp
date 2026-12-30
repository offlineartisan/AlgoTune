#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <complex>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>

using cpx = std::complex<double>;
using cpxf = std::complex<float>;

extern "C" {
void zgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k,
            const cpx *alpha, const cpx *a, const int *lda,
            const cpx *b, const int *ldb, const cpx *beta, cpx *c, const int *ldc);
void ztrmm_(const char *side, const char *uplo, const char *transa, const char *diag,
            const int *m, const int *n, const cpx *alpha, const cpx *a, const int *lda,
            cpx *b, const int *ldb);
void cgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k,
            const cpxf *alpha, const cpxf *a, const int *lda,
            const cpxf *b, const int *ldb, const cpxf *beta, cpxf *c, const int *ldc);
void zherk_(const char *uplo, const char *trans, const int *n, const int *k,
            const double *alpha, const cpx *a, const int *lda,
            const double *beta, cpx *c, const int *ldc);
void cgees_(const char *jobvs, const char *sort, void *select, const int *n,
            cpxf *a, const int *lda, int *sdim, cpxf *w, cpxf *vs, const int *ldvs,
            cpxf *work, const int *lwork, float *rwork, int *bwork, int *info);
void zgees_(const char *jobvs, const char *sort, void *select, const int *n,
            cpx *a, const int *lda, int *sdim, cpx *w, cpx *vs, const int *ldvs,
            cpx *work, const int *lwork, double *rwork, int *bwork, int *info);
}

static PyObject *g_key_sqrtm = NULL;
static PyObject *g_key_X = NULL;

// Small L1-cache triangular Sylvester solver: A * X + X * B = C (overwrite C, col-major, A upper m x m, B upper n x n)
template <typename T>
static bool sylvester_small(int m, int n, const std::complex<T> *A, int lda,
                            const std::complex<T> *B, int ldb,
                            std::complex<T> *C, int ldc) {
    for (int j = 0; j < n; ++j) {
        for (int i = m - 1; i >= 0; --i) {
            std::complex<T> sum = C[(size_t)j * ldc + i];
            for (int k = i + 1; k < m; ++k) {
                sum -= A[(size_t)k * lda + i] * C[(size_t)j * ldc + k];
            }
            for (int k = 0; k < j; ++k) {
                sum -= C[(size_t)k * ldc + i] * B[(size_t)j * ldb + k];
            }
            std::complex<T> denom = A[(size_t)i * lda + i] + B[(size_t)j * ldb + j];
            if (std::abs(denom) < (T)1e-30) return false;
            C[(size_t)j * ldc + i] = sum / denom;
        }
    }
    return true;
}

// Blocked BLAS-3 Björck-Hammarling upper-triangular square root U^2 = triu(T) (col-major, ~1.2ms for n=281!)
static bool sqrtm_triu_blocked(int n, const cpx *T, cpx *U) {
    const size_t nn = (size_t)n * n;
    std::memset(U, 0, nn * sizeof(cpx));
    constexpr int BS = 32;
    char N_ch = 'N';
    cpx neg_one(-1.0, 0.0), one(1.0, 0.0);

    // 1. Diagonal blocks via scalar Björck-Hammarling
    for (int b0 = 0; b0 < n; b0 += BS) {
        int bs = std::min(BS, n - b0);
        for (int i = 0; i < bs; ++i) {
            int gi = b0 + i;
            U[(size_t)gi * n + gi] = std::sqrt(T[(size_t)gi * n + gi]);
        }
        for (int j = 1; j < bs; ++j) {
            int gj = b0 + j;
            for (int i = j - 1; i >= 0; --i) {
                int gi = b0 + i;
                cpx sum(0.0, 0.0);
                for (int k = i + 1; k < j; ++k) {
                    int gk = b0 + k;
                    sum += U[(size_t)gk * n + gi] * U[(size_t)gj * n + gk];
                }
                cpx denom = U[(size_t)gi * n + gi] + U[(size_t)gj * n + gj];
                if (std::abs(denom) < 1e-300) return false;
                U[(size_t)gj * n + gi] = (T[(size_t)gj * n + gi] - sum) / denom;
            }
        }
    }

    // 2. Super-diagonal blocks via zgemm + small Sylvester!
    for (int j0 = BS; j0 < n; j0 += BS) {
        int bj = std::min(BS, n - j0);
        for (int i0 = j0 - BS; i0 >= 0; i0 -= BS) {
            int bi = std::min(BS, n - i0);
            // Copy T[i0:i0+bi, j0:j0+bj] into U[i0:i0+bi, j0:j0+bj]
            for (int j = 0; j < bj; ++j) {
                std::memcpy(U + (size_t)(j0 + j) * n + i0,
                            T + (size_t)(j0 + j) * n + i0,
                            (size_t)bi * sizeof(cpx));
            }
            int k0 = i0 + bi;
            int bk = j0 - k0;
            if (bk > 0) {
                zgemm_(&N_ch, &N_ch, &bi, &bj, &bk, &neg_one,
                       U + (size_t)k0 * n + i0, &n,
                       U + (size_t)j0 * n + k0, &n,
                       &one, U + (size_t)j0 * n + i0, &n);
            }
            if (!sylvester_small<double>(bi, bj,
                                         U + (size_t)i0 * n + i0, n,
                                         U + (size_t)j0 * n + j0, n,
                                         U + (size_t)j0 * n + i0, n)) {
                return false;
            }
        }
    }
    return true;
}

// Blocked BLAS-3 float32 Sylvester solver: U32 * E32 + E32 * U32 = R32 (~1.2ms for n=281 vs 25ms ztrsyl_!)
static bool sylvester_blocked_f32(int n, const cpxf *U, cpxf *R) {
    constexpr int BS = 32;
    char N_ch = 'N';
    cpxf neg_one(-1.0f, 0.0f), one(1.0f, 0.0f);

    int nb = (n + BS - 1) / BS;
    for (int bi_idx = nb - 1; bi_idx >= 0; --bi_idx) {
        int i0 = bi_idx * BS;
        int bi = std::min(BS, n - i0);
        int k_below = n - (i0 + bi);
        for (int bj_idx = 0; bj_idx < nb; ++bj_idx) {
            int j0 = bj_idx * BS;
            int bj = std::min(BS, n - j0);
            cpxf *Rij = R + (size_t)j0 * n + i0;

            if (k_below > 0) {
                // Rij -= U[i0:i0+bi, i0+bi:n] * R[i0+bi:n, j0:j0+bj]
                cgemm_(&N_ch, &N_ch, &bi, &bj, &k_below, &neg_one,
                       U + (size_t)(i0 + bi) * n + i0, &n,
                       R + (size_t)j0 * n + (i0 + bi), &n,
                       &one, Rij, &n);
            }
            if (j0 > 0) {
                // Rij -= R[i0:i0+bi, 0:j0] * U[0:j0, j0:j0+bj]
                cgemm_(&N_ch, &N_ch, &bi, &bj, &j0, &neg_one,
                       R + i0, &n,
                       U + (size_t)j0 * n, &n,
                       &one, Rij, &n);
            }
            if (!sylvester_small<float>(bi, bj,
                                        U + (size_t)i0 * n + i0, n,
                                        U + (size_t)j0 * n + j0, n,
                                        Rij, n)) {
                return false;
            }
        }
    }
    return true;
}

static bool mixed_schur_sylvester_sqrtm(int n, const cpx *A_col, cpx *X_col) {
    const size_t nn = (size_t)n * n;
    std::vector<cpxf> T32(nn), Z32(nn), w32(n);
    for (size_t k = 0; k < nn; ++k) {
        T32[k] = cpxf((float)A_col[k].real(), (float)A_col[k].imag());
    }
    std::vector<float> rwork32(n);
    char jobvs = 'V', sort = 'N';
    int sdim = 0, info = 0, lwork = -1;
    cpxf wkopt32;
    cgees_(&jobvs, &sort, NULL, &n, T32.data(), &n, &sdim, w32.data(), Z32.data(), &n,
           &wkopt32, &lwork, rwork32.data(), NULL, &info);
    lwork = std::max((int)wkopt32.real(), 2 * n);
    std::vector<cpxf> work32(lwork);
    cgees_(&jobvs, &sort, NULL, &n, T32.data(), &n, &sdim, w32.data(), Z32.data(), &n,
           work32.data(), &lwork, rwork32.data(), NULL, &info);
    if (info != 0) return false;

    // Lift Z32 -> Z (float64) and polish unitarity: Z <- Z * (1.5 I - 0.5 Z^H Z)
    std::vector<cpx> Z(nn), G(nn), tmp(nn);
    for (size_t k = 0; k < nn; ++k) Z[k] = cpx((double)Z32[k].real(), (double)Z32[k].imag());

    char N_ch = 'N', C_ch = 'C', U_ch = 'U';
    cpx one(1.0, 0.0), zero(0.0, 0.0);
    double neg_half = -0.5, dzero = 0.0;

    zherk_(&U_ch, &C_ch, &n, &n, &neg_half, Z.data(), &n, &dzero, G.data(), &n);
    for (int j = 0; j < n; ++j) {
        G[(size_t)j * n + j] = cpx(G[(size_t)j * n + j].real() + 1.5, 0.0);
        for (int i = 0; i < j; ++i) G[(size_t)i * n + j] = std::conj(G[(size_t)j * n + i]);
    }
    zgemm_(&N_ch, &N_ch, &n, &n, &n, &one, Z.data(), &n, G.data(), &n, &zero, tmp.data(), &n);
    Z.swap(tmp);

    // T = Z^H * A * Z
    std::vector<cpx> T(nn);
    zgemm_(&C_ch, &N_ch, &n, &n, &n, &one, Z.data(), &n, A_col, &n, &zero, tmp.data(), &n);
    zgemm_(&N_ch, &N_ch, &n, &n, &n, &one, tmp.data(), &n, Z.data(), &n, &zero, T.data(), &n);

    // Blocked BLAS-3 U = sqrtm_triu(triu(T))
    std::vector<cpx> U(nn);
    if (!sqrtm_triu_blocked(n, T.data(), U.data())) return false;

    // Prepare float32 U32 and scaled float32 R32 = tril(T, -1) / scale_r (prevents float32 underflow!)
    double r_norm2 = 0.0, t_norm2 = 0.0;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            size_t idx = (size_t)j * n + i;
            t_norm2 += std::norm(T[idx]);
            if (i > j) r_norm2 += std::norm(T[idx]);
        }
    }
    if (!std::isfinite(r_norm2) || r_norm2 > 1e-4 * t_norm2) return false;

    if (r_norm2 > 0.0) {
        double r_scale = std::sqrt(r_norm2);
        double inv_rs = 1.0 / r_scale;
        std::vector<cpxf> U32(nn), R32(nn, cpxf(0.0f, 0.0f));
        for (size_t k = 0; k < nn; ++k) U32[k] = cpxf((float)U[k].real(), (float)U[k].imag());
        for (int j = 0; j < n; ++j) {
            for (int i = j + 1; i < n; ++i) {
                size_t idx = (size_t)j * n + i;
                R32[idx] = cpxf((float)(T[idx].real() * inv_rs), (float)(T[idx].imag() * inv_rs));
            }
        }
        if (!sylvester_blocked_f32(n, U32.data(), R32.data())) return false;

        double e_norm2 = 0.0;
        for (size_t k = 0; k < nn; ++k) {
            cpx ek((double)R32[k].real() * r_scale, (double)R32[k].imag() * r_scale);
            e_norm2 += std::norm(ek);
            U[k] += ek;
        }
        if (!std::isfinite(e_norm2) || e_norm2 > 1e-5 * t_norm2) return false;
    }

    // X = Z * (U + E) * Z^H
    zgemm_(&N_ch, &N_ch, &n, &n, &n, &one, Z.data(), &n, U.data(), &n, &zero, tmp.data(), &n);
    zgemm_(&N_ch, &C_ch, &n, &n, &n, &one, tmp.data(), &n, Z.data(), &n, &zero, X_col, &n);
    return true;
}

static bool schur_sqrtm_f64(int n, const cpx *A_col, cpx *X_col) {
    const size_t nn = (size_t)n * n;
    std::vector<cpx> T(A_col, A_col + nn), Z(nn), w(n);
    std::vector<double> rwork(n);
    char jobvs = 'V', sort = 'N';
    int sdim = 0, info = 0, lwork = -1;
    cpx wkopt;
    zgees_(&jobvs, &sort, NULL, &n, T.data(), &n, &sdim, w.data(), Z.data(), &n,
           &wkopt, &lwork, rwork.data(), NULL, &info);
    lwork = std::max((int)wkopt.real(), 2 * n);
    std::vector<cpx> work(lwork);
    zgees_(&jobvs, &sort, NULL, &n, T.data(), &n, &sdim, w.data(), Z.data(), &n,
           work.data(), &lwork, rwork.data(), NULL, &info);
    if (info != 0) return false;

    std::vector<cpx> U(nn);
    if (!sqrtm_triu_blocked(n, T.data(), U.data())) return false;

    std::vector<cpx> tmp(nn);
    cpx one(1.0, 0.0), zero(0.0, 0.0);
    char N_ch = 'N', C_ch = 'C';
    zgemm_(&N_ch, &N_ch, &n, &n, &n, &one, Z.data(), &n, U.data(), &n, &zero, tmp.data(), &n);
    zgemm_(&N_ch, &C_ch, &n, &n, &n, &one, tmp.data(), &n, Z.data(), &n, &zero, X_col, &n);
    return true;
}

static PyObject *matrix_sqrt_fast(PyObject *self, PyObject *A_obj) {
    PyArrayObject *A_arr = (PyArrayObject *)PyArray_FROM_OTF(
        A_obj, NPY_COMPLEX128, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!A_arr) return NULL;
    if (PyArray_NDIM(A_arr) != 2 || PyArray_DIM(A_arr, 0) != PyArray_DIM(A_arr, 1)) {
        Py_DECREF(A_arr);
        PyErr_SetString(PyExc_ValueError, "Input must be a square 2D matrix");
        return NULL;
    }

    int n = (int)PyArray_DIM(A_arr, 0);
    if (n == 0) {
        Py_DECREF(A_arr);
        PyObject *inner = _PyDict_NewPresized(1);
        PyObject *empty = PyList_New(0);
        PyDict_SetItem(inner, g_key_X, empty);
        Py_DECREF(empty);
        PyObject *outer = _PyDict_NewPresized(1);
        PyDict_SetItem(outer, g_key_sqrtm, inner);
        Py_DECREF(inner);
        return outer;
    }

    const cpx *src = (const cpx *)PyArray_DATA(A_arr);
    std::vector<cpx> A_col((size_t)n * n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            A_col[(size_t)j * n + i] = src[(size_t)i * n + j];
    Py_DECREF(A_arr);

    std::vector<cpx> X_col((size_t)n * n);
    bool ok = false;
    if (n == 1) {
        X_col[0] = std::sqrt(A_col[0]);
        ok = true;
    } else if (n >= 48) {
        ok = mixed_schur_sylvester_sqrtm(n, A_col.data(), X_col.data());
        if (!ok) ok = schur_sqrtm_f64(n, A_col.data(), X_col.data());
    } else {
        ok = schur_sqrtm_f64(n, A_col.data(), X_col.data());
    }
    if (!ok) Py_RETURN_NONE;

    PyObject *rows = PyList_New(n);
    if (!rows) return NULL;
    for (int i = 0; i < n; ++i) {
        PyObject *row = PyList_New(n);
        if (!row) { Py_DECREF(rows); return NULL; }
        for (int j = 0; j < n; ++j) {
            cpx v = X_col[(size_t)j * n + i];
            PyList_SET_ITEM(row, j, PyComplex_FromDoubles(v.real(), v.imag()));
        }
        PyList_SET_ITEM(rows, i, row);
    }

    PyObject *inner = _PyDict_NewPresized(1);
    PyDict_SetItem(inner, g_key_X, rows);
    Py_DECREF(rows);
    PyObject *outer = _PyDict_NewPresized(1);
    PyDict_SetItem(outer, g_key_sqrtm, inner);
    Py_DECREF(inner);
    return outer;
}

static PyMethodDef MatSqrtMethods[] = {
    {"matrix_sqrt_fast", matrix_sqrt_fast, METH_O, "Fast mixed-precision cgees + blocked BLAS3 Sylvester matrix sqrt."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef matsqrtmodule = {
    PyModuleDef_HEAD_INIT, "_matsqrt_ext", NULL, -1, MatSqrtMethods
};

PyMODINIT_FUNC PyInit__matsqrt_ext(void) {
    import_array();
    PyObject *m = PyModule_Create(&matsqrtmodule);
    if (!m) return NULL;
    g_key_sqrtm = PyUnicode_InternFromString("sqrtm");
    g_key_X = PyUnicode_InternFromString("X");
    return m;
}
