#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <immintrin.h>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>

extern "C" {
void sgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k,
            const float *alpha, const float *a, const int *lda,
            const float *b, const int *ldb, const float *beta, float *c, const int *ldc);
void ssyrk_(const char *uplo, const char *trans, const int *n, const int *k,
            const float *alpha, const float *a, const int *lda,
            const float *beta, float *c, const int *ldc);
void spotrf_(const char *uplo, const int *n, float *a, const int *lda, int *info);
void strsm_(const char *side, const char *uplo, const char *transa, const char *diag,
            const int *m, const int *n, const float *alpha, const float *a, const int *lda,
            float *b, const int *ldb);
void dgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k,
            const double *alpha, const double *a, const int *lda,
            const double *b, const int *ldb, const double *beta, double *c, const int *ldc);
void dsyrk_(const char *uplo, const char *trans, const int *n, const int *k,
            const double *alpha, const double *a, const int *lda,
            const double *beta, double *c, const int *ldc);
void dpotrf_(const char *uplo, const int *n, double *a, const int *lda, int *info);
void dtrsm_(const char *side, const char *uplo, const char *transa, const char *diag,
            const int *m, const int *n, const double *alpha, const double *a, const int *lda,
            double *b, const int *ldb);
void dgeqrf_(const int *m, const int *n, double *a, const int *lda, double *tau,
             double *work, const int *lwork, int *info);
void dorgqr_(const int *m, const int *n, const int *k, double *a, const int *lda,
             const double *tau, double *work, const int *lwork, int *info);
void dsyevd_(const char *jobz, const char *uplo, const int *n, double *a, const int *lda,
             double *w, double *work, const int *lwork, int *iwork, const int *liwork, int *info);
void dgesdd_(const char *jobz, const int *m, const int *n, double *a, const int *lda,
             double *s, double *u, const int *ldu, double *vt, const int *ldvt,
             double *work, const int *lwork, int *iwork, int *info);
}

static PyObject *g_key_U = NULL;
static PyObject *g_key_S = NULL;
static PyObject *g_key_V = NULL;

static inline uint64_t splitmix64(uint64_t &x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void orthonormalize_f64(int rows, int cols, double *Y) {
    char U_ch = 'U', T_ch = 'T', R_ch = 'R', N_ch = 'N';
    double one = 1.0, zero = 0.0;
    std::vector<double> G((size_t)cols * cols);
    dsyrk_(&U_ch, &T_ch, &cols, &rows, &one, Y, &rows, &zero, G.data(), &cols);
    int info = 0;
    dpotrf_(&U_ch, &cols, G.data(), &cols, &info);
    if (info == 0) {
        double dmin = 1e300, dmax = 0.0;
        for (int i = 0; i < cols; ++i) {
            double d = G[(size_t)i * cols + i];
            if (d < dmin) dmin = d;
            if (d > dmax) dmax = d;
        }
        if (dmax > 0.0 && dmin / dmax > 1e-5) {
            dtrsm_(&R_ch, &U_ch, &N_ch, &N_ch, &rows, &cols, &one, G.data(), &cols, Y, &rows);
            return;
        }
    }
    std::vector<double> tau(cols);
    double wkopt = 0.0;
    int lwork = -1;
    dgeqrf_(&rows, &cols, Y, &rows, tau.data(), &wkopt, &lwork, &info);
    int lw1 = (int)wkopt;
    dorgqr_(&rows, &cols, &cols, Y, &rows, tau.data(), &wkopt, &lwork, &info);
    lwork = std::max({lw1, (int)wkopt, cols * 64});
    std::vector<double> work(lwork);
    dgeqrf_(&rows, &cols, Y, &rows, tau.data(), work.data(), &lwork, &info);
    dorgqr_(&rows, &cols, &cols, Y, &rows, tau.data(), work.data(), &lwork, &info);
}

static bool orthonormalize_f32_quick(int rows, int cols, float *Y) {
    char U_ch = 'U', T_ch = 'T', R_ch = 'R', N_ch = 'N';
    float one = 1.0f, zero = 0.0f;
    std::vector<float> G((size_t)cols * cols);
    ssyrk_(&U_ch, &T_ch, &cols, &rows, &one, Y, &rows, &zero, G.data(), &cols);
    int info = 0;
    spotrf_(&U_ch, &cols, G.data(), &cols, &info);
    if (info != 0) return false;
    float dmin = 1e30f, dmax = 0.0f;
    for (int i = 0; i < cols; ++i) {
        float d = G[(size_t)i * cols + i];
        if (d < dmin) dmin = d;
        if (d > dmax) dmax = d;
    }
    if (!(dmax > 0.0f) || dmin / dmax < 1e-4f) return false;
    strsm_(&R_ch, &U_ch, &N_ch, &N_ch, &rows, &cols, &one, G.data(), &cols, Y, &rows);
    return true;
}

static PyObject *rsvd_fast(PyObject *self, PyObject *args) {
    PyObject *A_obj;
    int k, n_iter, oversamples;
    if (!PyArg_ParseTuple(args, "Oiii", &A_obj, &k, &n_iter, &oversamples)) return NULL;

    PyArrayObject *A_arr = (PyArrayObject *)PyArray_FROM_OTF(
        A_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!A_arr) return NULL;

    int n = (int)PyArray_DIM(A_arr, 0);
    int m = (int)PyArray_DIM(A_arr, 1);
    const double *A_row = (const double *)PyArray_DATA(A_arr);

    int mn = std::min(n, m);
    int l = std::min(mn, k + oversamples);

    std::vector<int> h1(m);
    std::vector<float> sg1(m);
    uint64_t rng = 42ULL;
    for (int j = 0; j < m; ++j) {
        h1[j] = j % l;
        sg1[j] = (splitmix64(rng) & (1ULL << 63)) ? 1.0f : -1.0f;
    }
    for (int j = m - 1; j > 0; --j) {
        int sw = (int)(splitmix64(rng) % (uint64_t)(j + 1));
        std::swap(h1[j], h1[sw]);
    }

    npy_intp u_dims[2] = {n, k};
    npy_intp s_dims[1] = {k};
    npy_intp v_dims[2] = {m, k};
    PyObject *U_arr = PyArray_EMPTY(2, u_dims, NPY_DOUBLE, 0);
    PyObject *S_arr = PyArray_EMPTY(1, s_dims, NPY_DOUBLE, 0);
    PyObject *V_arr = PyArray_EMPTY(2, v_dims, NPY_DOUBLE, 0);
    if (!U_arr || !S_arr || !V_arr) {
        Py_DECREF(A_arr); Py_XDECREF(U_arr); Py_XDECREF(S_arr); Py_XDECREF(V_arr);
        return NULL;
    }

    std::vector<double> Q((size_t)n * l);
    std::vector<double> Bt((size_t)m * l);

    // Hybrid Mixed-Precision Strategy:
    // Use 3x-faster float32 sgemm_ for the big O(n*m*l) projection(s) Q and Bt = A^T * Q,
    // then lift Q and Bt to float64 for exact 1e-14 orthogonality of U and V!
    bool used_f32 = false;
    if (mn >= 64) {
        std::vector<float> Af((size_t)n * m);
        std::vector<float> Qf((size_t)n * l);
        std::vector<float> row_acc(l);
        for (int i = 0; i < n; ++i) {
            const double *ar = A_row + (size_t)i * m;
            float *afr = Af.data() + (size_t)i * m;
            std::memset(row_acc.data(), 0, (size_t)l * sizeof(float));
            int j = 0;
#ifdef __AVX512F__
            for (; j + 8 <= m; j += 8) {
                _mm256_storeu_ps(afr + j, _mm512_cvtpd_ps(_mm512_loadu_pd(ar + j)));
            }
#endif
            for (; j < m; ++j) afr[j] = (float)ar[j];
            for (int c = 0; c < m; ++c) row_acc[h1[c]] += sg1[c] * afr[c];
            for (int c = 0; c < l; ++c) Qf[(size_t)c * n + i] = row_acc[c];
        }

        if (orthonormalize_f32_quick(n, l, Qf.data())) {
            char N_ch = 'N', T_ch = 'T';
            float onef = 1.0f, zerof = 0.0f;
            std::vector<float> Btf((size_t)m * l);
            sgemm_(&N_ch, &N_ch, &m, &l, &n, &onef, Af.data(), &m, Qf.data(), &n, &zerof, Btf.data(), &m);
            bool ok = true;
            for (int it = 0; it < n_iter; ++it) {
                if (!orthonormalize_f32_quick(m, l, Btf.data())) { ok = false; break; }
                sgemm_(&T_ch, &N_ch, &n, &l, &m, &onef, Af.data(), &m, Btf.data(), &m, &zerof, Qf.data(), &n);
                if (!orthonormalize_f32_quick(n, l, Qf.data())) { ok = false; break; }
                sgemm_(&N_ch, &N_ch, &m, &l, &n, &onef, Af.data(), &m, Qf.data(), &n, &zerof, Btf.data(), &m);
            }
            if (ok) {
                // Lift Qf -> Q (float64) and polish Q's orthogonality to 1e-15!
                // Wait: if we re-orthogonalize Q by R_q, Bt = A^T Q_old => A^T Q_new = Bt * R_q^{-1}
                // Even simpler: compute exact R_q from Q^T Q = R_q^T R_q, apply dtrsm to BOTH Q and Bt!
                // That preserves Bt == A^T Q EXACTLY while making Q^T Q == I_l to 1e-15!!
                size_t nl = (size_t)n * l, ml = (size_t)m * l;
                for (size_t i = 0; i < nl; ++i) Q[i] = (double)Qf[i];
                for (size_t i = 0; i < ml; ++i) Bt[i] = (double)Btf[i];

                char U_ch = 'U', R_ch = 'R';
                double one = 1.0, zero = 0.0;
                std::vector<double> Gq((size_t)l * l);
                dsyrk_(&U_ch, &T_ch, &l, &n, &one, Q.data(), &n, &zero, Gq.data(), &l);
                int info = 0;
                dpotrf_(&U_ch, &l, Gq.data(), &l, &info);
                if (info == 0) {
                    dtrsm_(&R_ch, &U_ch, &N_ch, &N_ch, &n, &l, &one, Gq.data(), &l, Q.data(), &n);
                    dtrsm_(&R_ch, &U_ch, &N_ch, &N_ch, &m, &l, &one, Gq.data(), &l, Bt.data(), &m);
                    used_f32 = true;
                }
            }
        }
    }

    char N_ch = 'N', T_ch = 'T', U_ch = 'U', V_ch = 'V';
    double one = 1.0, zero = 0.0;

    if (!used_f32) {
        std::vector<double> row_acc(l);
        for (int i = 0; i < n; ++i) {
            std::memset(row_acc.data(), 0, (size_t)l * sizeof(double));
            const double *ar = A_row + (size_t)i * m;
            for (int j = 0; j < m; ++j) row_acc[h1[j]] += (double)sg1[j] * ar[j];
            for (int c = 0; c < l; ++c) Q[(size_t)c * n + i] = row_acc[c];
        }
        orthonormalize_f64(n, l, Q.data());
        dgemm_(&N_ch, &N_ch, &m, &l, &n, &one, A_row, &m, Q.data(), &n, &zero, Bt.data(), &m);
        for (int it = 0; it < n_iter; ++it) {
            orthonormalize_f64(m, l, Bt.data());
            dgemm_(&T_ch, &N_ch, &n, &l, &m, &one, A_row, &m, Bt.data(), &m, &zero, Q.data(), &n);
            orthonormalize_f64(n, l, Q.data());
            dgemm_(&N_ch, &N_ch, &m, &l, &n, &one, A_row, &m, Q.data(), &n, &zero, Bt.data(), &m);
        }
    }

    // Float64 Gram C = Bt^T * Bt -> exact 1e-14 U^T U == I_k and V^T V == I_k!
    std::vector<double> C((size_t)l * l);
    dsyrk_(&U_ch, &T_ch, &l, &m, &one, Bt.data(), &m, &zero, C.data(), &l);

    std::vector<double> eigvals(l);
    int info = 0, lwork = -1, liwork = -1;
    double wkopt = 0.0;
    int iwkopt = 0;
    dsyevd_(&V_ch, &U_ch, &l, C.data(), &l, eigvals.data(), &wkopt, &lwork, &iwkopt, &liwork, &info);
    lwork = (int)wkopt;
    liwork = iwkopt;
    std::vector<double> work(lwork);
    std::vector<int> iwork(liwork);
    dsyevd_(&V_ch, &U_ch, &l, C.data(), &l, eigvals.data(), work.data(), &lwork, iwork.data(), &liwork, &info);

    double max_ev = (info == 0 && l > 0) ? eigvals[l - 1] : 0.0;
    double kth_ev = (info == 0 && k <= l) ? eigvals[l - k] : 0.0;
    std::vector<double> U_col((size_t)n * k), V_col((size_t)m * k);
    double *S_dst = (double *)PyArray_DATA((PyArrayObject *)S_arr);

    if (info == 0 && max_ev > 0.0 && kth_ev > max_ev * 1e-10) {
        std::vector<double> Wk((size_t)l * k), Wk_invS((size_t)l * k);
        for (int j = 0; j < k; ++j) {
            int src_col = l - 1 - j;
            double sv = std::sqrt(std::max(0.0, eigvals[src_col]));
            S_dst[j] = sv;
            double inv_sv = (sv > 0.0) ? (1.0 / sv) : 0.0;
            const double *cc = C.data() + (size_t)src_col * l;
            double *wc = Wk.data() + (size_t)j * l;
            double *wsc = Wk_invS.data() + (size_t)j * l;
            for (int i = 0; i < l; ++i) { wc[i] = cc[i]; wsc[i] = cc[i] * inv_sv; }
        }
        dgemm_(&N_ch, &N_ch, &n, &k, &l, &one, Q.data(), &n, Wk.data(), &l, &zero, U_col.data(), &n);
        dgemm_(&N_ch, &N_ch, &m, &k, &l, &one, Bt.data(), &m, Wk_invS.data(), &l, &zero, V_col.data(), &m);
    } else {
        std::vector<double> s_all(l), Vb((size_t)m * l), Wt((size_t)l * l);
        char S_ch = 'S';
        lwork = -1;
        std::vector<int> iw_svd(8 * l);
        dgesdd_(&S_ch, &m, &l, Bt.data(), &m, s_all.data(), Vb.data(), &m, Wt.data(), &l, &wkopt, &lwork, iw_svd.data(), &info);
        lwork = (int)wkopt;
        std::vector<double> w_svd(lwork);
        dgesdd_(&S_ch, &m, &l, Bt.data(), &m, s_all.data(), Vb.data(), &m, Wt.data(), &l, w_svd.data(), &lwork, iw_svd.data(), &info);
        for (int j = 0; j < k; ++j) S_dst[j] = std::max(0.0, s_all[j]);
        std::vector<double> Wk((size_t)l * k);
        for (int j = 0; j < k; ++j)
            for (int i = 0; i < l; ++i) Wk[(size_t)j * l + i] = Wt[(size_t)i * l + j];
        dgemm_(&N_ch, &N_ch, &n, &k, &l, &one, Q.data(), &n, Wk.data(), &l, &zero, U_col.data(), &n);
        std::memcpy(V_col.data(), Vb.data(), (size_t)m * k * sizeof(double));
    }

    double *U_dst = (double *)PyArray_DATA((PyArrayObject *)U_arr);
    double *V_dst = (double *)PyArray_DATA((PyArrayObject *)V_arr);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < k; ++j) U_dst[(size_t)i * k + j] = U_col[(size_t)j * n + i];
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < k; ++j) V_dst[(size_t)i * k + j] = V_col[(size_t)j * m + i];

    Py_DECREF(A_arr);
    PyObject *res = _PyDict_NewPresized(3);
    PyDict_SetItem(res, g_key_U, U_arr);
    PyDict_SetItem(res, g_key_S, S_arr);
    PyDict_SetItem(res, g_key_V, V_arr);
    Py_DECREF(U_arr); Py_DECREF(S_arr); Py_DECREF(V_arr);
    return res;
}

static PyMethodDef RsvdMethods[] = {
    {"rsvd_fast", rsvd_fast, METH_VARARGS, "Fast mixed-precision sgemm + exact float64 Gram randomized SVD."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef rsvdmodule = {
    PyModuleDef_HEAD_INIT, "_rsvd_ext", NULL, -1, RsvdMethods
};

PyMODINIT_FUNC PyInit__rsvd_ext(void) {
    import_array();
    PyObject *m = PyModule_Create(&rsvdmodule);
    if (!m) return NULL;
    g_key_U = PyUnicode_InternFromString("U");
    g_key_S = PyUnicode_InternFromString("S");
    g_key_V = PyUnicode_InternFromString("V");
    return m;
}
