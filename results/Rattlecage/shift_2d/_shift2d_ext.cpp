#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <immintrin.h>
#include <omp.h>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>

static PyObject *g_key_out = NULL;

static constexpr double Z1 = -0.26794919243112270647;
static constexpr double ANTI_SCALE = Z1 / (Z1 * Z1 - 1.0);

static inline int mirror_idx(int idx, int n) {
    if (n <= 1) return 0;
    int period = 2 * (n - 1);
    if (idx < 0) idx = -idx;
    if (idx >= n) {
        idx %= period;
        if (idx >= n) idx = period - idx;
    }
    return idx;
}

static inline void cubic_weights(double f, double w[4]) {
    double omf = 1.0 - f;
    double f2 = f * f;
    double f3 = f2 * f;
    w[0] = omf * omf * omf;
    w[1] = 3.0 * f3 - 6.0 * f2 + 4.0;
    w[2] = -3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0;
    w[3] = f3;
}

static void prefilter_1d_scalar(const double * __restrict__ src, double * __restrict__ dst, int n) {
    if (n <= 1) {
        if (n == 1) dst[0] = src[0] / 6.0;
        return;
    }
    double c0 = 0.0;
    if (n >= 26) {
        double zp = 1.0;
        for (int k = 0; k < 26; ++k) {
            c0 += src[k] * zp;
            zp *= Z1;
        }
    } else {
        double z_nm1 = std::pow(Z1, n - 1);
        double z_2nm2 = z_nm1 * z_nm1;
        double sum = src[0] + z_nm1 * src[n - 1];
        double zp = Z1;
        double z2 = z_2nm2 / Z1;
        for (int k = 1; k < n - 1; ++k) {
            sum += src[k] * (zp + z2);
            zp *= Z1; z2 /= Z1;
        }
        c0 = sum / (1.0 - z_2nm2);
    }

    dst[0] = c0;
    for (int i = 1; i < n; ++i) dst[i] = src[i] + Z1 * dst[i - 1];

    dst[n - 1] = ANTI_SCALE * (dst[n - 1] + Z1 * dst[n - 2]);
    for (int i = n - 2; i >= 0; --i) dst[i] = Z1 * (dst[i + 1] - dst[i]);
}

static void shift_1d_row(const double * __restrict__ c, double * __restrict__ out, int W, double sc) {
    int j_start = (int)std::ceil(sc);
    int j_end = (int)std::floor((double)(W - 1) + sc);
    if (j_start < 0) j_start = 0;
    if (j_end >= W) j_end = W - 1;

    if (j_start > j_end) {
        std::memset(out, 0, (size_t)W * sizeof(double));
        return;
    }
    if (j_start > 0) std::memset(out, 0, (size_t)j_start * sizeof(double));
    if (j_end + 1 < W) std::memset(out + j_end + 1, 0, (size_t)(W - 1 - j_end) * sizeof(double));

    if (W == 1) { out[0] = c[0] * 6.0; return; }

    double t0 = (double)j_start - sc;
    int k0 = (int)std::floor(t0);
    double f = t0 - (double)k0;
    double w[4];
    cubic_weights(f, w);
    double w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    int j_int_lo = j_start + std::max(0, 1 - k0);
    int j_int_hi = j_start + std::min(j_end - j_start, (W - 3) - k0);

    for (int j = j_start; j < std::min(j_int_lo, j_end + 1); ++j) {
        double t = (double)j - sc;
        int k = (int)std::floor(t);
        if (k == W - 1) k = W - 2;
        double wj[4];
        cubic_weights(t - (double)k, wj);
        out[j] = wj[0] * c[mirror_idx(k - 1, W)] + wj[1] * c[mirror_idx(k, W)]
               + wj[2] * c[mirror_idx(k + 1, W)] + wj[3] * c[mirror_idx(k + 2, W)];
    }

    if (j_int_lo <= j_int_hi) {
        int j = j_int_lo;
        int offset = k0 - j_start;
#ifdef __AVX512F__
        __m512d vw0 = _mm512_set1_pd(w0);
        __m512d vw1 = _mm512_set1_pd(w1);
        __m512d vw2 = _mm512_set1_pd(w2);
        __m512d vw3 = _mm512_set1_pd(w3);
        for (; j + 8 <= j_int_hi + 1; j += 8) {
            const double *p = c + j + offset;
            __m512d acc = _mm512_mul_pd(vw0, _mm512_loadu_pd(p - 1));
            acc = _mm512_fmadd_pd(vw1, _mm512_loadu_pd(p), acc);
            acc = _mm512_fmadd_pd(vw2, _mm512_loadu_pd(p + 1), acc);
            acc = _mm512_fmadd_pd(vw3, _mm512_loadu_pd(p + 2), acc);
            _mm512_storeu_pd(out + j, acc);
        }
#endif
        for (; j <= j_int_hi; ++j) {
            const double *p = c + j + offset;
            out[j] = w0 * p[-1] + w1 * p[0] + w2 * p[1] + w3 * p[2];
        }
    }

    int r_start = std::max(j_start, j_int_hi + 1);
    for (int j = r_start; j <= j_end; ++j) {
        double t = (double)j - sc;
        int k = (int)std::floor(t);
        if (k == W - 1) k = W - 2;
        double wj[4];
        cubic_weights(t - (double)k, wj);
        out[j] = wj[0] * c[mirror_idx(k - 1, W)] + wj[1] * c[mirror_idx(k, W)]
               + wj[2] * c[mirror_idx(k + 1, W)] + wj[3] * c[mirror_idx(k + 2, W)];
    }
}

static std::vector<double> g_vbuf;

static PyObject *shift_2d_fast(PyObject *self, PyObject *args) {
    PyObject *img_obj;
    double sr, sc;
    if (!PyArg_ParseTuple(args, "Odd", &img_obj, &sr, &sc)) return NULL;

    PyArrayObject *img_arr = (PyArrayObject *)PyArray_FROM_OTF(
        img_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!img_arr) return NULL;
    if (PyArray_NDIM(img_arr) != 2) {
        Py_DECREF(img_arr);
        PyErr_SetString(PyExc_ValueError, "Image must be 2D");
        return NULL;
    }

    int H = (int)PyArray_DIM(img_arr, 0);
    int W = (int)PyArray_DIM(img_arr, 1);
    npy_intp dims[2] = {H, W};
    PyObject *out_arr = PyArray_EMPTY(2, dims, NPY_DOUBLE, 0);
    if (!out_arr) { Py_DECREF(img_arr); return NULL; }

    if (H == 0 || W == 0) {
        Py_DECREF(img_arr);
        PyObject *res = _PyDict_NewPresized(1);
        PyDict_SetItem(res, g_key_out, out_arr);
        Py_DECREF(out_arr);
        return res;
    }

    const double *src = (const double *)PyArray_DATA(img_arr);
    double *out = (double *)PyArray_DATA((PyArrayObject *)out_arr);

    int r_start = (int)std::ceil(sr);
    int r_end = (int)std::floor((double)(H - 1) + sr);
    if (r_start < 0) r_start = 0;
    if (r_end >= H) r_end = H - 1;

    if (r_start > r_end) {
        std::memset(out, 0, (size_t)H * W * sizeof(double));
        Py_DECREF(img_arr);
        PyObject *res = _PyDict_NewPresized(1);
        PyDict_SetItem(res, g_key_out, out_arr);
        Py_DECREF(out_arr);
        return res;
    }

    if (r_start > 0) std::memset(out, 0, (size_t)r_start * W * sizeof(double));
    if (r_end + 1 < H) std::memset(out + (size_t)(r_end + 1) * W, 0, (size_t)(H - 1 - r_end) * W * sizeof(double));

    if ((size_t)g_vbuf.size() < (size_t)H * W) g_vbuf.resize((size_t)H * W);
    double *vc = g_vbuf.data();

    int n_threads = ((size_t)H * W >= 65536) ? std::min(12, omp_get_max_threads()) : 1;

    // Step 1: OpenMP column-striped AVX-512 vertical prefilter (each thread owns contiguous column tile!)
    if (H <= 1) {
        for (int j = 0; j < W; ++j) vc[j] = src[j] / 6.0;
    } else {
        int strips = n_threads;
        #pragma omp parallel num_threads(n_threads)
        {
            int tid = omp_get_thread_num();
            // Align strip boundaries to 8 doubles (64 bytes = 1 cache line, zero false sharing!)
            int blocks = (W + 7) / 8;
            int b0 = (blocks * tid) / strips;
            int b1 = (blocks * (tid + 1)) / strips;
            int c0 = b0 * 8;
            int c1 = std::min(W, b1 * 8);

            if (c0 < c1) {
                // Init row 0 in [c0, c1)
                std::memset(vc + c0, 0, (size_t)(c1 - c0) * sizeof(double));
                if (H >= 26) {
                    double zp = 1.0;
                    for (int k = 0; k < 26; ++k) {
                        const double *rk = src + (size_t)k * W;
                        int j = c0;
#ifdef __AVX512F__
                        __m512d vz = _mm512_set1_pd(zp);
                        for (; j + 8 <= c1; j += 8) {
                            __m512d acc = _mm512_loadu_pd(vc + j);
                            acc = _mm512_fmadd_pd(vz, _mm512_loadu_pd(rk + j), acc);
                            _mm512_storeu_pd(vc + j, acc);
                        }
#endif
                        for (; j < c1; ++j) vc[j] += rk[j] * zp;
                        zp *= Z1;
                    }
                } else {
                    double z_nm1 = std::pow(Z1, H - 1);
                    double z_2nm2 = z_nm1 * z_nm1;
                    double inv_denom = 1.0 / (1.0 - z_2nm2);
                    for (int j = c0; j < c1; ++j) vc[j] = src[j] + z_nm1 * src[(size_t)(H - 1) * W + j];
                    double zp = Z1, z2 = z_2nm2 / Z1;
                    for (int k = 1; k < H - 1; ++k) {
                        double w = zp + z2;
                        const double *rk = src + (size_t)k * W;
                        for (int j = c0; j < c1; ++j) vc[j] += rk[j] * w;
                        zp *= Z1; z2 /= Z1;
                    }
                    for (int j = c0; j < c1; ++j) vc[j] *= inv_denom;
                }

                // Causal downwards
                for (int i = 1; i < H; ++i) {
                    const double *s_row = src + (size_t)i * W;
                    const double *p_row = vc + (size_t)(i - 1) * W;
                    double *c_row = vc + (size_t)i * W;
                    int j = c0;
#ifdef __AVX512F__
                    __m512d vz = _mm512_set1_pd(Z1);
                    for (; j + 8 <= c1; j += 8) {
                        __m512d v = _mm512_fmadd_pd(vz, _mm512_loadu_pd(p_row + j), _mm512_loadu_pd(s_row + j));
                        _mm512_storeu_pd(c_row + j, v);
                    }
#endif
                    for (; j < c1; ++j) c_row[j] = s_row[j] + Z1 * p_row[j];
                }

                // Anticausal init
                {
                    double *last = vc + (size_t)(H - 1) * W;
                    const double *prev = vc + (size_t)(H - 2) * W;
                    int j = c0;
#ifdef __AVX512F__
                    __m512d vz = _mm512_set1_pd(Z1);
                    __m512d vas = _mm512_set1_pd(ANTI_SCALE);
                    for (; j + 8 <= c1; j += 8) {
                        __m512d v = _mm512_fmadd_pd(vz, _mm512_loadu_pd(prev + j), _mm512_loadu_pd(last + j));
                        _mm512_storeu_pd(last + j, _mm512_mul_pd(vas, v));
                    }
#endif
                    for (; j < c1; ++j) last[j] = ANTI_SCALE * (last[j] + Z1 * prev[j]);
                }

                // Anticausal upwards
                for (int i = H - 2; i >= 0; --i) {
                    const double *n_row = vc + (size_t)(i + 1) * W;
                    double *c_row = vc + (size_t)i * W;
                    int j = c0;
#ifdef __AVX512F__
                    __m512d vz = _mm512_set1_pd(Z1);
                    for (; j + 8 <= c1; j += 8) {
                        __m512d diff = _mm512_sub_pd(_mm512_loadu_pd(n_row + j), _mm512_loadu_pd(c_row + j));
                        _mm512_storeu_pd(c_row + j, _mm512_mul_pd(vz, diff));
                    }
#endif
                    for (; j < c1; ++j) c_row[j] = Z1 * (n_row[j] - c_row[j]);
                }
            }
        }
    }

    // Step 2 & 3 fused across valid rows in OpenMP parallel!
    #pragma omp parallel num_threads(n_threads)
    {
        std::vector<double> tbuf((size_t)2 * W);
        double *row_tmp = tbuf.data();
        double *row_hc = tbuf.data() + W;

        #pragma omp for schedule(static)
        for (int r = r_start; r <= r_end; ++r) {
            if (H == 1) {
                for (int j = 0; j < W; ++j) row_tmp[j] = vc[j] * 6.0;
            } else {
                double t = (double)r - sr;
                int k = (int)std::floor(t);
                if (k == H - 1) k = H - 2;
                double wr[4];
                cubic_weights(t - (double)k, wr);
                const double *r0 = vc + (size_t)mirror_idx(k - 1, H) * W;
                const double *r1 = vc + (size_t)mirror_idx(k, H) * W;
                const double *r2 = vc + (size_t)mirror_idx(k + 1, H) * W;
                const double *r3 = vc + (size_t)mirror_idx(k + 2, H) * W;
                int j = 0;
#ifdef __AVX512F__
                __m512d vw0 = _mm512_set1_pd(wr[0]);
                __m512d vw1 = _mm512_set1_pd(wr[1]);
                __m512d vw2 = _mm512_set1_pd(wr[2]);
                __m512d vw3 = _mm512_set1_pd(wr[3]);
                for (; j + 8 <= W; j += 8) {
                    __m512d acc = _mm512_mul_pd(vw0, _mm512_loadu_pd(r0 + j));
                    acc = _mm512_fmadd_pd(vw1, _mm512_loadu_pd(r1 + j), acc);
                    acc = _mm512_fmadd_pd(vw2, _mm512_loadu_pd(r2 + j), acc);
                    acc = _mm512_fmadd_pd(vw3, _mm512_loadu_pd(r3 + j), acc);
                    _mm512_storeu_pd(row_tmp + j, acc);
                }
#endif
                for (; j < W; ++j) {
                    row_tmp[j] = wr[0] * r0[j] + wr[1] * r1[j] + wr[2] * r2[j] + wr[3] * r3[j];
                }
            }
            prefilter_1d_scalar(row_tmp, row_hc, W);
            shift_1d_row(row_hc, out + (size_t)r * W, W, sc);
        }
    }

    Py_DECREF(img_arr);
    PyObject *res = _PyDict_NewPresized(1);
    PyDict_SetItem(res, g_key_out, out_arr);
    Py_DECREF(out_arr);
    return res;
}

static PyMethodDef ShiftMethods[] = {
    {"shift_2d_fast", shift_2d_fast, METH_VARARGS, "Fast OpenMP + AVX-512 separable cubic B-spline 2D shift."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef shiftmodule = {
    PyModuleDef_HEAD_INIT,
    "_shift2d_ext",
    NULL,
    -1,
    ShiftMethods
};

PyMODINIT_FUNC PyInit__shift2d_ext(void) {
    import_array();
    PyObject *m = PyModule_Create(&shiftmodule);
    if (!m) return NULL;
    g_key_out = PyUnicode_InternFromString("shifted_image");
    return m;
}
