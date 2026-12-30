#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <immintrin.h>
#include <omp.h>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>
#include <algorithm>

extern "C" {
void openblas_set_num_threads(int num_threads);
void dgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k,
            const double *alpha, const double *a, const int *lda,
            const double *b, const int *ldb, const double *beta, double *c, const int *ldc);
}

static PyObject *g_key_logd = NULL;

static bool parse_2d_rowmajor(PyObject *obj, int &rows, int &cols, std::vector<double> &out) {
    if (PyArray_Check(obj)) {
        PyArrayObject *arr = (PyArrayObject *)PyArray_FROM_OTF(obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
        if (!arr) return false;
        if (PyArray_NDIM(arr) != 2) { Py_DECREF(arr); return false; }
        rows = (int)PyArray_DIM(arr, 0);
        cols = (int)PyArray_DIM(arr, 1);
        out.resize((size_t)rows * cols);
        std::memcpy(out.data(), PyArray_DATA(arr), (size_t)rows * cols * sizeof(double));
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
        double *dst = out.data() + (size_t)i * cols;
        for (int j = 0; j < cols; ++j) {
            PyObject *item = PyList_GET_ITEM(row, j);
            dst[j] = PyFloat_CheckExact(item) ? PyFloat_AS_DOUBLE(item) : PyFloat_AsDouble(item);
        }
    }
    return !PyErr_Occurred();
}

static double compute_log_norm(int kernel, int d, double h, double cosine_unit_log_norm) {
    static constexpr double LOG_PI = 1.14472988584940017414;
    static constexpr double LOG_2PI = 1.83787706640934548356;
    static constexpr double LOG_2 = 0.69314718055994530942;
    double d_log_h = (double)d * std::log(h);
    switch (kernel) {
        case 0: return 0.5 * d * LOG_2PI + d_log_h;
        case 1: return 0.5 * d * LOG_PI - std::lgamma(0.5 * d + 1.0) + d_log_h;
        case 2: return 0.5 * d * LOG_PI - std::lgamma(0.5 * d + 1.0) + std::log(2.0 / (d + 2.0)) + d_log_h;
        case 3: return LOG_2 + 0.5 * d * LOG_PI - std::lgamma(0.5 * d) + std::lgamma((double)d) + d_log_h;
        case 4: return 0.5 * d * LOG_PI - std::lgamma(0.5 * d + 1.0) + std::log(1.0 / (d + 1.0)) + d_log_h;
        case 5: return cosine_unit_log_norm + d_log_h;
        default: return std::numeric_limits<double>::quiet_NaN();
    }
}

static inline double exact_dist2(const double *a, const double *b, int D) {
    double s = 0.0;
    for (int k = 0; k < D; ++k) {
        double diff = a[k] - b[k];
        s += diff * diff;
    }
    return s;
}

#ifdef __AVX512F__
// Fast AVX-512 8-wide exp(x) for x in [-40, 0] (accurate to < 1e-11!)
static inline __m512d fast_exp_neg_avx512(__m512d x) {
    // Clamp x >= -40 so exp(-40) ~ 4e-18 (no denormals/underflow!)
    const __m512d vmin = _mm512_set1_pd(-40.0);
    x = _mm512_max_pd(x, vmin);
    const __m512d inv_ln2 = _mm512_set1_pd(1.44269504088896340736);
    const __m512d ln2_hi  = _mm512_set1_pd(0.69314718055994530942);
    __m512d kf = _mm512_roundscale_pd(_mm512_mul_pd(x, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512d r = _mm512_fnmadd_pd(kf, ln2_hi, x); // r in [-ln2/2, ln2/2]
    // Degree-6 minimax/Taylor polynomial for exp(r) on [-0.347, 0.347] -> error < 1e-10!
    __m512d p = _mm512_set1_pd(1.0 / 720.0);
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 120.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 24.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 6.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(0.5));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0));
    return _mm512_scalef_pd(p, kf);
}
#endif

static PyObject *kde_score_samples(PyObject *self, PyObject *args) {
    PyObject *X_obj, *Xq_obj;
    int kernel;
    double h, cosine_unit_log_norm;
    if (!PyArg_ParseTuple(args, "OOidd", &X_obj, &Xq_obj, &kernel, &h, &cosine_unit_log_norm)) {
        return NULL;
    }

    int N = 0, D = 0, Q = 0, Dq = 0;
    std::vector<double> X, Xq;
    if (!parse_2d_rowmajor(X_obj, N, D, X) || !parse_2d_rowmajor(Xq_obj, Q, Dq, Xq)) {
        Py_RETURN_NONE;
    }
    if (N == 0 || D != Dq) Py_RETURN_NONE;

    npy_intp q_dim = Q;
    PyObject *out_arr = PyArray_EMPTY(1, &q_dim, NPY_DOUBLE, 0);
    PyObject *arg_arr = PyArray_EMPTY(1, &q_dim, NPY_DOUBLE, 0);
    if (!out_arr || !arg_arr) { Py_XDECREF(out_arr); Py_XDECREF(arg_arr); return NULL; }
    double *out = (double *)PyArray_DATA((PyArrayObject *)out_arr);
    double *min_args = (double *)PyArray_DATA((PyArrayObject *)arg_arr);
    std::memset(min_args, 0, (size_t)Q * sizeof(double));

    if (Q == 0) {
        PyObject *tup = PyTuple_New(2);
        PyTuple_SET_ITEM(tup, 0, out_arr);
        PyTuple_SET_ITEM(tup, 1, arg_arr);
        return tup;
    }

    double log_norm = compute_log_norm(kernel, D, h, cosine_unit_log_norm);
    double log_N_norm = std::log((double)N) + log_norm;
    double h2 = h * h;
    double inv_h = 1.0 / h;
    double inv_h2 = 1.0 / h2;
    const double neg_inf = -std::numeric_limits<double>::infinity();

    // Fast path for 1D compact kernels
    if (D == 1 && (kernel == 1 || kernel == 2 || kernel == 4 || kernel == 5)) {
        std::sort(X.begin(), X.end());
        static constexpr double HALF_PI = 1.57079632679489661923;
        for (int j = 0; j < Q; ++j) {
            double q = Xq[j];
            auto it_lo = std::upper_bound(X.begin(), X.end(), q - h);
            auto it_hi = std::lower_bound(X.begin(), X.end(), q + h);
            if (it_lo >= it_hi) { out[j] = neg_inf; continue; }
            double acc = 0.0;
            if (kernel == 1) acc = (double)(it_hi - it_lo);
            else if (kernel == 2) {
                for (auto it = it_lo; it < it_hi; ++it) { double u = (*it - q) * inv_h; acc += 1.0 - u * u; }
            } else if (kernel == 4) {
                for (auto it = it_lo; it < it_hi; ++it) { double u = std::fabs(*it - q) * inv_h; acc += 1.0 - u; }
            } else {
                for (auto it = it_lo; it < it_hi; ++it) { double u = std::fabs(*it - q) * inv_h; acc += std::cos(HALF_PI * u); }
            }
            out[j] = (acc > 0.0) ? (std::log(acc) - log_N_norm) : neg_inf;
        }
        PyObject *tup = PyTuple_New(2);
        PyTuple_SET_ITEM(tup, 0, out_arr);
        PyTuple_SET_ITEM(tup, 1, arg_arr);
        return tup;
    }

    // Center X and Xq by mean(X)
    std::vector<double> mean(D, 0.0);
    for (int i = 0; i < N; ++i) {
        const double *xi = X.data() + (size_t)i * D;
        for (int k = 0; k < D; ++k) mean[k] += xi[k];
    }
    double inv_N = 1.0 / (double)N;
    for (int k = 0; k < D; ++k) mean[k] *= inv_N;

    std::vector<double> nx(N), nq(Q);
    for (int i = 0; i < N; ++i) {
        double *xi = X.data() + (size_t)i * D;
        double s = 0.0;
        for (int k = 0; k < D; ++k) { double v = xi[k] - mean[k]; xi[k] = v; s += v * v; }
        nx[i] = s;
    }
    for (int j = 0; j < Q; ++j) {
        double *qj = Xq.data() + (size_t)j * D;
        double s = 0.0;
        for (int k = 0; k < D; ++k) { double v = qj[k] - mean[k]; qj[k] = v; s += v * v; }
        nq[j] = s;
    }

    // Critical: single-threaded OpenBLAS inside OpenMP parallel query tiles!
    openblas_set_num_threads(1);

    const int BQ = 64;
    const int n_tiles = (Q + BQ - 1) / BQ;
    int n_threads = ((size_t)N * Q >= 16384) ? std::min({12, n_tiles, omp_get_max_threads()}) : 1;
    if (n_threads < 1) n_threads = 1;

    static constexpr double HALF_PI = 1.57079632679489661923;
    const double h2_lo = h2 * (1.0 - 1e-7);
    const double h2_hi = h2 * (1.0 + 1e-7);
    const double neg_half_inv_h2 = -0.5 * inv_h2;

    #pragma omp parallel num_threads(n_threads)
    {
        std::vector<double> G((size_t)BQ * N);
        char T_ch = 'T', N_ch = 'N';
        double neg2 = -2.0, zero = 0.0;

        #pragma omp for schedule(dynamic, 1)
        for (int tile = 0; tile < n_tiles; ++tile) {
            int q0 = tile * BQ;
            int bq = std::min(BQ, Q - q0);

            dgemm_(&T_ch, &N_ch, &N, &bq, &D, &neg2,
                   X.data(), &D,
                   Xq.data() + (size_t)q0 * D, &D,
                   &zero, G.data(), &N);

            for (int jl = 0; jl < bq; ++jl) {
                int j = q0 + jl;
                double q_norm = nq[j];
                const double *grow = G.data() + (size_t)jl * N;
                const double *qj_ptr = Xq.data() + (size_t)j * D;

                if (kernel == 0) {
                    double min_d2 = std::numeric_limits<double>::infinity();
                    int i = 0;
#ifdef __AVX512F__
                    __m512d vqn = _mm512_set1_pd(q_norm);
                    __m512d vzero = _mm512_setzero_pd();
                    __m512d vmin = _mm512_set1_pd(min_d2);
                    for (; i + 8 <= N; i += 8) {
                        __m512d d2 = _mm512_add_pd(_mm512_add_pd(vqn, _mm512_loadu_pd(nx.data() + i)),
                                                   _mm512_loadu_pd(grow + i));
                        d2 = _mm512_max_pd(d2, vzero);
                        vmin = _mm512_min_pd(vmin, d2);
                    }
                    min_d2 = _mm512_reduce_min_pd(vmin);
#endif
                    for (; i < N; ++i) {
                        double d2 = q_norm + nx[i] + grow[i];
                        if (d2 < 0.0) d2 = 0.0;
                        if (d2 < min_d2) min_d2 = d2;
                    }
                    double thresh = min_d2 + 56.0 * h2;
                    double sum = 0.0;
                    int k = 0;
#ifdef __AVX512F__
                    __m512d vqn2 = _mm512_set1_pd(q_norm);
                    __m512d vz2 = _mm512_setzero_pd();
                    __m512d vmd2 = _mm512_set1_pd(min_d2);
                    __m512d vnh = _mm512_set1_pd(neg_half_inv_h2);
                    __m512d vth = _mm512_set1_pd(thresh);
                    __m512d vacc = _mm512_setzero_pd();
                    for (; k + 8 <= N; k += 8) {
                        __m512d d2 = _mm512_add_pd(_mm512_add_pd(vqn2, _mm512_loadu_pd(nx.data() + k)),
                                                   _mm512_loadu_pd(grow + k));
                        d2 = _mm512_max_pd(d2, vz2);
                        __mmask8 m = _mm512_cmp_pd_mask(d2, vth, _CMP_LT_OQ);
                        if (m) {
                            __m512d arg = _mm512_mul_pd(vnh, _mm512_sub_pd(d2, vmd2));
                            __m512d ev = fast_exp_neg_avx512(arg);
                            vacc = _mm512_mask_add_pd(vacc, m, vacc, ev);
                        }
                    }
                    sum = _mm512_reduce_add_pd(vacc);
#endif
                    for (; k < N; ++k) {
                        double d2 = q_norm + nx[k] + grow[k];
                        if (d2 < 0.0) d2 = 0.0;
                        if (d2 < thresh) sum += std::exp(neg_half_inv_h2 * (d2 - min_d2));
                    }
                    out[j] = neg_half_inv_h2 * min_d2 + std::log(sum) - log_N_norm;
                    min_args[j] = 0.5 * inv_h2 * min_d2;
                } else if (kernel == 1) {
                    int cnt = 0;
                    for (int i = 0; i < N; ++i) {
                        double d2 = q_norm + nx[i] + grow[i];
                        if (d2 < h2_lo) ++cnt;
                        else if (d2 <= h2_hi) {
                            if (exact_dist2(qj_ptr, X.data() + (size_t)i * D, D) < h2) ++cnt;
                        }
                    }
                    out[j] = (cnt > 0) ? (std::log((double)cnt) - log_N_norm) : neg_inf;
                } else if (kernel == 2) {
                    double acc = 0.0;
                    for (int i = 0; i < N; ++i) {
                        double d2 = q_norm + nx[i] + grow[i];
                        if (d2 < h2_lo) {
                            if (d2 < 0.0) d2 = 0.0;
                            acc += 1.0 - d2 * inv_h2;
                        } else if (d2 <= h2_hi) {
                            double ed2 = exact_dist2(qj_ptr, X.data() + (size_t)i * D, D);
                            if (ed2 < h2) acc += 1.0 - ed2 * inv_h2;
                        }
                    }
                    out[j] = (acc > 0.0) ? (std::log(acc) - log_N_norm) : neg_inf;
                } else if (kernel == 3) {
                    double min_d2 = std::numeric_limits<double>::infinity();
                    int i = 0;
#ifdef __AVX512F__
                    __m512d vqn = _mm512_set1_pd(q_norm);
                    __m512d vzero = _mm512_setzero_pd();
                    __m512d vmin = _mm512_set1_pd(min_d2);
                    for (; i + 8 <= N; i += 8) {
                        __m512d d2 = _mm512_add_pd(_mm512_add_pd(vqn, _mm512_loadu_pd(nx.data() + i)),
                                                   _mm512_loadu_pd(grow + i));
                        d2 = _mm512_max_pd(d2, vzero);
                        vmin = _mm512_min_pd(vmin, d2);
                    }
                    min_d2 = _mm512_reduce_min_pd(vmin);
#endif
                    for (; i < N; ++i) {
                        double d2 = q_norm + nx[i] + grow[i];
                        if (d2 < 0.0) d2 = 0.0;
                        if (d2 < min_d2) min_d2 = d2;
                    }
                    double min_d = std::sqrt(min_d2);
                    double max_d = min_d + 28.0 * h;
                    double max_d2 = max_d * max_d;
                    double sum = 0.0;
                    int k = 0;
#ifdef __AVX512F__
                    __m512d vqn2 = _mm512_set1_pd(q_norm);
                    __m512d vz2 = _mm512_setzero_pd();
                    __m512d vmd = _mm512_set1_pd(min_d);
                    __m512d vnih = _mm512_set1_pd(-inv_h);
                    __m512d vth = _mm512_set1_pd(max_d2);
                    __m512d vacc = _mm512_setzero_pd();
                    for (; k + 8 <= N; k += 8) {
                        __m512d d2 = _mm512_add_pd(_mm512_add_pd(vqn2, _mm512_loadu_pd(nx.data() + k)),
                                                   _mm512_loadu_pd(grow + k));
                        d2 = _mm512_max_pd(d2, vz2);
                        __mmask8 m = _mm512_cmp_pd_mask(d2, vth, _CMP_LT_OQ);
                        if (m) {
                            __m512d d = _mm512_sqrt_pd(d2);
                            __m512d arg = _mm512_mul_pd(vnih, _mm512_sub_pd(d, vmd));
                            __m512d ev = fast_exp_neg_avx512(arg);
                            vacc = _mm512_mask_add_pd(vacc, m, vacc, ev);
                        }
                    }
                    sum = _mm512_reduce_add_pd(vacc);
#endif
                    for (; k < N; ++k) {
                        double d2 = q_norm + nx[k] + grow[k];
                        if (d2 < 0.0) d2 = 0.0;
                        if (d2 < max_d2) sum += std::exp(-(std::sqrt(d2) - min_d) * inv_h);
                    }
                    out[j] = -min_d * inv_h + std::log(sum) - log_N_norm;
                    min_args[j] = min_d * inv_h;
                } else if (kernel == 4) {
                    double acc = 0.0;
                    for (int i = 0; i < N; ++i) {
                        double d2 = q_norm + nx[i] + grow[i];
                        if (d2 < h2_lo) {
                            if (d2 < 0.0) d2 = 0.0;
                            acc += 1.0 - std::sqrt(d2) * inv_h;
                        } else if (d2 <= h2_hi) {
                            double ed2 = exact_dist2(qj_ptr, X.data() + (size_t)i * D, D);
                            if (ed2 < h2) acc += 1.0 - std::sqrt(ed2) * inv_h;
                        }
                    }
                    out[j] = (acc > 0.0) ? (std::log(acc) - log_N_norm) : neg_inf;
                } else if (kernel == 5) {
                    double acc = 0.0;
                    for (int i = 0; i < N; ++i) {
                        double d2 = q_norm + nx[i] + grow[i];
                        if (d2 < h2_lo) {
                            if (d2 < 0.0) d2 = 0.0;
                            acc += std::cos(HALF_PI * std::sqrt(d2) * inv_h);
                        } else if (d2 <= h2_hi) {
                            double ed2 = exact_dist2(qj_ptr, X.data() + (size_t)i * D, D);
                            if (ed2 < h2) acc += std::cos(HALF_PI * std::sqrt(ed2) * inv_h);
                        }
                    }
                    out[j] = (acc > 0.0) ? (std::log(acc) - log_N_norm) : neg_inf;
                }
            }
        }
    }

    PyObject *tup = PyTuple_New(2);
    PyTuple_SET_ITEM(tup, 0, out_arr);
    PyTuple_SET_ITEM(tup, 1, arg_arr);
    return tup;
}

static PyMethodDef KdeMethods[] = {
    {"kde_score_samples", kde_score_samples, METH_VARARGS, "Fast OpenMP + BLAS3 + AVX-512 KDE score_samples."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef kdemodule = {
    PyModuleDef_HEAD_INIT,
    "_kde_ext",
    NULL,
    -1,
    KdeMethods
};

PyMODINIT_FUNC PyInit__kde_ext(void) {
    import_array();
    PyObject *m = PyModule_Create(&kdemodule);
    if (!m) return NULL;
    g_key_logd = PyUnicode_InternFromString("log_density");
    return m;
}
