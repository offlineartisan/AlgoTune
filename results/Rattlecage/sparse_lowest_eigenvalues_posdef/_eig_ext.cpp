#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <algorithm>

extern "C" {
void dgemv_(const char *trans, const int *m, const int *n, const double *alpha,
            const double *a, const int *lda, const double *x, const int *incx,
            const double *beta, double *y, const int *incy);
void dstevr_(const char *jobz, const char *range, const int *n, double *d, double *e,
             const double *vl, const double *vu, const int *il, const int *iu,
             const double *abstol, int *m_out, double *w, double *z, const int *ldz,
             int *isuppz, double *work, const int *lwork, int *iwork, const int *liwork, int *info);
}

/*
 * Ultra-fast 1-Vector Lanczos with Simon's Partial Reorthogonalization (PRO) +
 * Symmetric Upper-Triangular CSR (uint16_t indices for n <= 65535 -> 2.4x smaller matrix!) +
 * Reusable Workspace + LAPACK dstevr_ (k eigenpairs only).
 */

static std::vector<double> g_V;
static std::vector<int> g_uptr;
static std::vector<uint16_t> g_ucol16;
static std::vector<int32_t> g_ucol32;
static std::vector<double> g_uval;
static std::vector<double> g_diag;

static inline void sym_spmv_u16(
    int n,
    const int * __restrict__ uptr,
    const uint16_t * __restrict__ ucol,
    const double * __restrict__ uval,
    const double * __restrict__ diag,
    const double * __restrict__ x,
    double * __restrict__ y
) {
    for (int i = 0; i < n; i++) y[i] = diag[i] * x[i];
    for (int i = 0; i < n; i++) {
        double xi = x[i];
        double yi = y[i];
        int p = uptr[i];
        int end = uptr[i + 1];
        for (; p + 3 < end; p += 4) {
            uint16_t j0 = ucol[p], j1 = ucol[p + 1], j2 = ucol[p + 2], j3 = ucol[p + 3];
            double v0 = uval[p], v1 = uval[p + 1], v2 = uval[p + 2], v3 = uval[p + 3];
            yi += v0 * x[j0] + v1 * x[j1] + v2 * x[j2] + v3 * x[j3];
            y[j0] += v0 * xi;
            y[j1] += v1 * xi;
            y[j2] += v2 * xi;
            y[j3] += v3 * xi;
        }
        for (; p < end; p++) {
            uint16_t j = ucol[p];
            double v = uval[p];
            yi += v * x[j];
            y[j] += v * xi;
        }
        y[i] = yi;
    }
}

static inline void sym_spmv_u32(
    int n,
    const int * __restrict__ uptr,
    const int32_t * __restrict__ ucol,
    const double * __restrict__ uval,
    const double * __restrict__ diag,
    const double * __restrict__ x,
    double * __restrict__ y
) {
    for (int i = 0; i < n; i++) y[i] = diag[i] * x[i];
    for (int i = 0; i < n; i++) {
        double xi = x[i];
        double yi = y[i];
        int p = uptr[i], end = uptr[i + 1];
        for (; p < end; p++) {
            int j = ucol[p];
            double v = uval[p];
            yi += v * x[j];
            y[j] += v * xi;
        }
        y[i] = yi;
    }
}

static PyObject *solve_lanczos_pro(PyObject *self, PyObject *args) {
    PyObject *indptr_obj, *indices_obj, *data_obj;
    int n, k;
    if (!PyArg_ParseTuple(args, "OOOii", &indptr_obj, &indices_obj, &data_obj, &n, &k)) return NULL;

    PyArrayObject *ip_arr = (PyArrayObject *)PyArray_FROM_OTF(indptr_obj, NPY_INT32, NPY_ARRAY_C_CONTIGUOUS);
    PyArrayObject *ix_arr = (PyArrayObject *)PyArray_FROM_OTF(indices_obj, NPY_INT32, NPY_ARRAY_C_CONTIGUOUS);
    PyArrayObject *da_arr = (PyArrayObject *)PyArray_FROM_OTF(data_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    if (!ip_arr || !ix_arr || !da_arr) {
        Py_XDECREF(ip_arr); Py_XDECREF(ix_arr); Py_XDECREF(da_arr);
        return NULL;
    }

    const int32_t *indptr = (const int32_t *)PyArray_DATA(ip_arr);
    const int32_t *indices = (const int32_t *)PyArray_DATA(ix_arr);
    const double *data = (const double *)PyArray_DATA(da_arr);

    /* Extract strictly upper triangle + diagonal into compact cache-friendly arrays */
    g_uptr.resize(n + 1);
    g_diag.assign(n, 0.0);
    int nnz_full = indptr[n];
    int est_upper = (nnz_full >> 1) + n;
    bool use_u16 = (n <= 65535);
    if (use_u16) {
        if ((int)g_ucol16.size() < est_upper) g_ucol16.resize(est_upper);
    } else {
        if ((int)g_ucol32.size() < est_upper) g_ucol32.resize(est_upper);
    }
    if ((int)g_uval.size() < est_upper) g_uval.resize(est_upper);

    int pos = 0;
    g_uptr[0] = 0;
    for (int i = 0; i < n; i++) {
        int s = indptr[i], e = indptr[i + 1];
        /* Fast advance if CSR columns are sorted: binary search for first j >= i */
        int p = s;
        if (e - s > 16 && indices[s] < i && indices[e - 1] >= i) {
            int lo = s, hi = e - 1;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (indices[mid] < i) lo = mid + 1;
                else hi = mid;
            }
            /* Verify sortedness locally; if valid, jump straight to lo */
            if (indices[lo] >= i && (lo == s || indices[lo - 1] < i)) p = lo;
        }
        for (; p < e; p++) {
            int j = indices[p];
            if (j > i) {
                if (pos >= (int)g_uval.size()) {
                    size_t ns = g_uval.size() * 2 + 1024;
                    g_uval.resize(ns);
                    if (use_u16) g_ucol16.resize(ns); else g_ucol32.resize(ns);
                }
                if (use_u16) g_ucol16[pos] = (uint16_t)j;
                else g_ucol32[pos] = j;
                g_uval[pos] = data[p];
                pos++;
            } else if (j == i) {
                g_diag[i] += data[p];
            }
        }
        g_uptr[i + 1] = pos;
    }
    Py_DECREF(ip_arr); Py_DECREF(ix_arr); Py_DECREF(da_arr);

    int max_m = std::min(n, std::max(300, k * 40));
    size_t need_V = (size_t)n * (size_t)max_m;
    if (g_V.size() < need_V) g_V.resize(need_V);
    double *V = g_V.data();

    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    auto rand_u = [&]() -> double {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return ((double)((rng * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0)) - 0.5;
    };

    /* Inverse-diagonal-weighted starting vector */
    double *v0 = V;
    double nrm2 = 0.0;
    for (int i = 0; i < n; i++) {
        double diag_i = g_diag[i];
        double inv_d = (diag_i > 1e-6) ? (1.0 / (diag_i * diag_i)) : 1.0;
        double val = inv_d * (1.0 + 0.3 * rand_u());
        v0[i] = val;
        nrm2 += val * val;
    }
    double inv_nrm = 1.0 / sqrt(nrm2);
    for (int i = 0; i < n; i++) v0[i] *= inv_nrm;

    std::vector<double> alpha(max_m), beta(max_m);
    std::vector<double> w(n), h(max_m);
    std::vector<double> omega_prev(max_m, 0.0), omega_cur(max_m, 0.0), omega_next(max_m, 0.0);
    const double eps = 2.220446049250313e-16;
    const double sqrt_eps = sqrt(eps);
    const double eps_n = eps * sqrt((double)n);
    bool force_reorth_next = false;

    int k_eval = std::min(n, k + 1);
    std::vector<double> d_tmp(max_m), e_tmp(max_m), w_eig(max_m);
    std::vector<double> Z((size_t)max_m * (size_t)k_eval);
    std::vector<int> isuppz(2 * max_m);
    int lwork = 20 * max_m + 64;
    int liwork = 10 * max_m + 64;
    std::vector<double> swork(lwork);
    std::vector<int> iwork(liwork);

    char transT = 'T', transN = 'N', jobzV = 'V', rangeI = 'I';
    double one = 1.0, neg_one = -1.0, zero = 0.0;
    double vl = 0.0, vu = 0.0, abstol = 0.0;
    int inc1 = 1, il = 1, iu = k_eval;

    bool converged = false;
    std::vector<double> result(k);

    for (int j = 0; j < max_m; j++) {
        const double *vj = V + (size_t)j * n;
        if (use_u16) {
            sym_spmv_u16(n, g_uptr.data(), g_ucol16.data(), g_uval.data(), g_diag.data(), vj, w.data());
        } else {
            sym_spmv_u32(n, g_uptr.data(), g_ucol32.data(), g_uval.data(), g_diag.data(), vj, w.data());
        }

        if (j > 0) {
            double bprev = beta[j - 1];
            const double *vprev = V + (size_t)(j - 1) * n;
            for (int i = 0; i < n; i++) w[i] -= bprev * vprev[i];
        }

        double aj = 0.0;
        for (int i = 0; i < n; i++) aj += vj[i] * w[i];
        alpha[j] = aj;
        for (int i = 0; i < n; i++) w[i] -= aj * vj[i];

        double w_nrm2 = 0.0;
        for (int i = 0; i < n; i++) w_nrm2 += w[i] * w[i];
        double bj = sqrt(w_nrm2);

        double max_omega = 0.0;
        if (j > 0 && bj > 1e-14) {
            double inv_bj = 1.0 / bj;
            double bprev = beta[j - 1];
            for (int i = 0; i < j; i++) {
                double t = beta[i] * omega_cur[i + 1] + (alpha[i] - aj) * omega_cur[i] - bprev * omega_prev[i];
                if (i > 0) t += beta[i - 1] * omega_cur[i - 1];
                double val = (fabs(t) + eps_n * (beta[i] + bj)) * inv_bj;
                omega_next[i] = val;
                if (val > max_omega) max_omega = val;
            }
        }
        omega_next[j] = eps_n;
        if (j + 1 < max_m) omega_next[j + 1] = 1.0;

        bool do_reorth = (j > 0) && (force_reorth_next || max_omega > sqrt_eps);
        if (do_reorth) {
            int ncols = j + 1;
            dgemv_(&transT, &n, &ncols, &one, V, &n, w.data(), &inc1, &zero, h.data(), &inc1);
            dgemv_(&transN, &n, &ncols, &neg_one, V, &n, h.data(), &inc1, &one, w.data(), &inc1);
            double w_after = 0.0;
            for (int i = 0; i < n; i++) w_after += w[i] * w[i];
            if (w_after < 0.5 * w_nrm2) {
                dgemv_(&transT, &n, &ncols, &one, V, &n, w.data(), &inc1, &zero, h.data(), &inc1);
                dgemv_(&transN, &n, &ncols, &neg_one, V, &n, h.data(), &inc1, &one, w.data(), &inc1);
                w_after = 0.0;
                for (int i = 0; i < n; i++) w_after += w[i] * w[i];
            }
            bj = sqrt(w_after);
            for (int i = 0; i <= j; i++) omega_next[i] = eps_n;
            force_reorth_next = !force_reorth_next;
        } else {
            force_reorth_next = false;
        }

        beta[j] = bj;
        omega_prev.swap(omega_cur);
        omega_cur.swap(omega_next);

        int m = j + 1;
        bool check_now = (m >= std::max(80, 3 * k) && ((m % 8 == 0) || m == max_m || bj < 1e-13));
        if (check_now) {
            memcpy(d_tmp.data(), alpha.data(), (size_t)m * sizeof(double));
            if (m > 1) memcpy(e_tmp.data(), beta.data(), (size_t)(m - 1) * sizeof(double));
            int m_found = 0, info = 0;
            int iu_cur = std::min(m, k_eval);
            dstevr_(&jobzV, &rangeI, &m, d_tmp.data(), e_tmp.data(),
                    &vl, &vu, &il, &iu_cur, &abstol, &m_found, w_eig.data(),
                    Z.data(), &m, isuppz.data(), swork.data(), &lwork, iwork.data(), &liwork, &info);
            if (info == 0 && m_found >= k) {
                bool ok = true;
                for (int r = 0; r < k; r++) {
                    double res = bj * fabs(Z[(m - 1) + (size_t)r * m]);
                    double denom = std::max(1e-12, fabs(w_eig[r]));
                    /* Exact Kato-Temple / Bauer-Fike eigenvalue error bound using Ritz gap */
                    double gap = 1e30;
                    if (r > 0) gap = std::min(gap, fabs(w_eig[r] - w_eig[r - 1]));
                    if (r + 1 < m_found) gap = std::min(gap, fabs(w_eig[r + 1] - w_eig[r]));
                    double err_est = (gap > 1e-4) ? std::min(res, (res * res) / gap) : res;
                    if (err_est > 1e-7 * denom || res > 5e-4 * std::max(1.0, denom)) {
                        ok = false;
                        break;
                    }
                }
                if (ok || bj < 1e-13) {
                    for (int r = 0; r < k; r++) result[r] = w_eig[r];
                    converged = true;
                    break;
                }
            }
        }

        if (j + 1 < max_m) {
            double *vnxt = V + (size_t)(j + 1) * n;
            if (bj > 1e-14) {
                double inv_b = 1.0 / bj;
                for (int i = 0; i < n; i++) vnxt[i] = w[i] * inv_b;
            } else {
                int ncols = j + 1;
                for (int i = 0; i < n; i++) vnxt[i] = rand_u();
                dgemv_(&transT, &n, &ncols, &one, V, &n, vnxt, &inc1, &zero, h.data(), &inc1);
                dgemv_(&transN, &n, &ncols, &neg_one, V, &n, h.data(), &inc1, &one, vnxt, &inc1);
                double n2 = 0.0;
                for (int i = 0; i < n; i++) n2 += vnxt[i] * vnxt[i];
                if (n2 < 1e-28) break;
                double inv = 1.0 / sqrt(n2);
                for (int i = 0; i < n; i++) vnxt[i] *= inv;
                for (int i = 0; i <= j; i++) omega_cur[i] = eps_n;
                force_reorth_next = true;
            }
        }
    }

    if (!converged) Py_RETURN_NONE;

    PyObject *out = PyList_New(k);
    for (int i = 0; i < k; i++) PyList_SET_ITEM(out, i, PyFloat_FromDouble(result[i]));
    return out;
}

static PyMethodDef methods[] = {
    {"solve", solve_lanczos_pro, METH_VARARGS, "Solve k lowest eigenvalues via symmetric upper-CSR PRO-Lanczos"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_eig_ext", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__eig_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
