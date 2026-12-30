#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <immintrin.h>

static constexpr double POLE = -0.267949192431122706472553658494127633057194746189619;
static constexpr double GAIN = 6.0;

static std::vector<double> g_pad_buf;

static inline void filter_line_mirror_scalar(double *c, int n) {
    if (n <= 1) return;
    const double z = POLE;
    for (int i = 0; i < n; ++i) c[i] *= GAIN;
    double c0;
    if (n < 24) {
        double z_n = std::pow(z, (double)(n - 1));
        double sum = c[0];
        double zn = z;
        for (int k = 1; k < n; ++k) { sum += zn * c[k]; zn *= z; }
        double zn_back = z_n * z;
        for (int k = n - 2; k >= 1; --k) { sum += zn_back * c[k]; zn_back *= z; }
        c0 = sum / (1.0 - z_n * z_n);
    } else {
        double sum = c[0];
        double zn = z;
        for (int k = 1; k < 24; ++k) { sum += zn * c[k]; zn *= z; }
        c0 = sum;
    }
    c[0] = c0;
    for (int i = 1; i < n; ++i) c[i] += z * c[i - 1];
    c[n - 1] = (z / (z * z - 1.0)) * (z * c[n - 2] + c[n - 1]);
    for (int i = n - 2; i >= 0; --i) c[i] = z * (c[i + 1] - c[i]);
}

// Filter 8 rows simultaneously to break the 4-cycle FMA IIR latency chain!
static void filter_rows_mirror_8x(double *base, int H, int W, int stride) {
    if (W <= 1) return;
    if (W < 24) {
        for (int r = 0; r < H; ++r) filter_line_mirror_scalar(base + (size_t)r * stride, W);
        return;
    }
    const double z = POLE;
    const double anti_scale = z / (z * z - 1.0);
    // Precompute powers of z * GAIN for causal init
    double zp[24];
    zp[0] = GAIN;
    for (int k = 1; k < 24; ++k) zp[k] = zp[k - 1] * z;

    int r = 0;
    for (; r + 8 <= H; r += 8) {
        double *r0 = base + (size_t)(r + 0) * stride;
        double *r1 = base + (size_t)(r + 1) * stride;
        double *r2 = base + (size_t)(r + 2) * stride;
        double *r3 = base + (size_t)(r + 3) * stride;
        double *r4 = base + (size_t)(r + 4) * stride;
        double *r5 = base + (size_t)(r + 5) * stride;
        double *r6 = base + (size_t)(r + 6) * stride;
        double *r7 = base + (size_t)(r + 7) * stride;

        double s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
        for (int k = 0; k < 24; ++k) {
            double zk = zp[k];
            s0 += zk * r0[k]; s1 += zk * r1[k]; s2 += zk * r2[k]; s3 += zk * r3[k];
            s4 += zk * r4[k]; s5 += zk * r5[k]; s6 += zk * r6[k]; s7 += zk * r7[k];
        }
        r0[0] = s0; r1[0] = s1; r2[0] = s2; r3[0] = s3;
        r4[0] = s4; r5[0] = s5; r6[0] = s6; r7[0] = s7;

        // Causal pass (fuses *GAIN into causal recurrence!)
        for (int i = 1; i < W; ++i) {
            s0 = r0[i] * GAIN + z * s0; r0[i] = s0;
            s1 = r1[i] * GAIN + z * s1; r1[i] = s1;
            s2 = r2[i] * GAIN + z * s2; r2[i] = s2;
            s3 = r3[i] * GAIN + z * s3; r3[i] = s3;
            s4 = r4[i] * GAIN + z * s4; r4[i] = s4;
            s5 = r5[i] * GAIN + z * s5; r5[i] = s5;
            s6 = r6[i] * GAIN + z * s6; r6[i] = s6;
            s7 = r7[i] * GAIN + z * s7; r7[i] = s7;
        }

        // Anticausal init
        s0 = anti_scale * (z * r0[W - 2] + s0); r0[W - 1] = s0;
        s1 = anti_scale * (z * r1[W - 2] + s1); r1[W - 1] = s1;
        s2 = anti_scale * (z * r2[W - 2] + s2); r2[W - 1] = s2;
        s3 = anti_scale * (z * r3[W - 2] + s3); r3[W - 1] = s3;
        s4 = anti_scale * (z * r4[W - 2] + s4); r4[W - 1] = s4;
        s5 = anti_scale * (z * r5[W - 2] + s5); r5[W - 1] = s5;
        s6 = anti_scale * (z * r6[W - 2] + s6); r6[W - 1] = s6;
        s7 = anti_scale * (z * r7[W - 2] + s7); r7[W - 1] = s7;

        // Anticausal pass
        for (int i = W - 2; i >= 0; --i) {
            s0 = z * (s0 - r0[i]); r0[i] = s0;
            s1 = z * (s1 - r1[i]); r1[i] = s1;
            s2 = z * (s2 - r2[i]); r2[i] = s2;
            s3 = z * (s3 - r3[i]); r3[i] = s3;
            s4 = z * (s4 - r4[i]); r4[i] = s4;
            s5 = z * (s5 - r5[i]); r5[i] = s5;
            s6 = z * (s6 - r6[i]); r6[i] = s6;
            s7 = z * (s7 - r7[i]); r7[i] = s7;
        }
    }
    for (; r < H; ++r) {
        filter_line_mirror_scalar(base + (size_t)r * stride, W);
    }
}

// Column-wise cubic B-spline prefilter vectorized across W directly inside padded buffer (fused GAIN!)
static void filter_cols_mirror_strided(double *base, int H, int W, int stride) {
    if (H <= 1) return;
    const double z = POLE;
    const double anti_scale = z / (z * z - 1.0);

    if (H < 24) {
        std::vector<double> col(H);
        for (int x = 0; x < W; ++x) {
            for (int y = 0; y < H; ++y) col[y] = base[(size_t)y * stride + x];
            filter_line_mirror_scalar(col.data(), H);
            for (int y = 0; y < H; ++y) base[(size_t)y * stride + x] = col[y];
        }
        return;
    }

    double zp[24];
    zp[0] = GAIN;
    for (int k = 1; k < 24; ++k) zp[k] = zp[k - 1] * z;

    // Causal init for row 0
    double *__restrict__ row0 = base;
    for (int x = 0; x < W; ++x) row0[x] *= GAIN;
    for (int k = 1; k < 24; ++k) {
        const double *__restrict__ rk = base + (size_t)k * stride;
        const double zk = zp[k];
        #pragma GCC ivdep
        for (int x = 0; x < W; ++x) row0[x] += zk * rk[x];
    }
    // Causal pass (fuses *GAIN!)
    for (int y = 1; y < H; ++y) {
        double *__restrict__ cur = base + (size_t)y * stride;
        const double *__restrict__ prev = base + (size_t)(y - 1) * stride;
        #pragma GCC ivdep
        for (int x = 0; x < W; ++x) cur[x] = cur[x] * GAIN + z * prev[x];
    }
    // Anticausal init
    {
        double *__restrict__ last = base + (size_t)(H - 1) * stride;
        const double *__restrict__ prev = base + (size_t)(H - 2) * stride;
        #pragma GCC ivdep
        for (int x = 0; x < W; ++x) last[x] = anti_scale * (z * prev[x] + last[x]);
    }
    // Anticausal pass
    for (int y = H - 2; y >= 0; --y) {
        double *__restrict__ cur = base + (size_t)y * stride;
        const double *__restrict__ next = base + (size_t)(y + 1) * stride;
        #pragma GCC ivdep
        for (int x = 0; x < W; ++x) cur[x] = z * (next[x] - cur[x]);
    }
}

static inline int mirror_idx(int idx, int len) {
    if (len <= 1) return 0;
    int period = 2 * (len - 1);
    if (idx < 0) idx = -idx;
    if (idx >= len) {
        idx = idx % period;
        if (idx >= len) idx = period - idx;
    }
    return idx;
}

static inline void cosdg_sindg(double angle, double &c, double &s) {
    double r = std::fmod(angle, 360.0);
    if (r < 0.0) r += 360.0;
    if (r == 0.0) { c = 1.0; s = 0.0; return; }
    if (r == 90.0) { c = 0.0; s = 1.0; return; }
    if (r == 180.0) { c = -1.0; s = 0.0; return; }
    if (r == 270.0) { c = 0.0; s = -1.0; return; }
    constexpr double DEG2RAD = 3.141592653589793238462643383279502884 / 180.0;
    double rad = angle * DEG2RAD;
    c = std::cos(rad);
    s = std::sin(rad);
}

static inline void clip_interval(double a, double b, double lo_v, double hi_v, double &c_lo, double &c_hi) {
    // Solve lo_v <= a + b * col <= hi_v
    if (b > 0.0) {
        double l = (lo_v - a) / b;
        double h = (hi_v - a) / b;
        if (l > c_lo) c_lo = l;
        if (h < c_hi) c_hi = h;
    } else if (b < 0.0) {
        double l = (hi_v - a) / b;
        double h = (lo_v - a) / b;
        if (l > c_lo) c_lo = l;
        if (h < c_hi) c_hi = h;
    } else {
        if (a < lo_v || a > hi_v) { c_lo = 1.0; c_hi = -1.0; }
    }
}

static PyObject *py_rotate_2d(PyObject *self, PyObject *args) {
    PyObject *img_obj;
    double angle;
    if (!PyArg_ParseTuple(args, "Od", &img_obj, &angle)) return NULL;

    PyArrayObject *arr = (PyArrayObject *)PyArray_FROM_OTF(img_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!arr) return NULL;
    if (PyArray_NDIM(arr) != 2) {
        Py_DECREF(arr);
        PyErr_SetString(PyExc_ValueError, "image must be 2D");
        return NULL;
    }

    const int H = (int)PyArray_DIM(arr, 0);
    const int W = (int)PyArray_DIM(arr, 1);
    const double *src = (const double *)PyArray_DATA(arr);

    npy_intp dims[2] = {H, W};
    PyObject *out_obj = PyArray_EMPTY(2, dims, NPY_DOUBLE, 0);
    if (!out_obj) { Py_DECREF(arr); return NULL; }
    double *dst = (double *)PyArray_DATA((PyArrayObject *)out_obj);

    if (H == 0 || W == 0) { Py_DECREF(arr); return out_obj; }

    double c, s;
    cosdg_sindg(angle, c, s);

    if (s == 0.0 && c == 1.0) {
        std::memcpy(dst, src, (size_t)H * (size_t)W * sizeof(double));
        Py_DECREF(arr);
        return out_obj;
    }
    if (s == 0.0 && c == -1.0) {
        for (int r = 0; r < H; ++r) {
            const double *sr = src + (H - 1 - r) * W;
            double *dr = dst + r * W;
            for (int col = 0; col < W; ++col) dr[col] = sr[W - 1 - col];
        }
        Py_DECREF(arr);
        return out_obj;
    }
    if (c == 0.0 && H == W) {
        if (s == 1.0) {
            for (int r = 0; r < H; ++r) {
                double *dr = dst + r * W;
                for (int col = 0; col < W; ++col) dr[col] = src[col * W + (W - 1 - r)];
            }
            Py_DECREF(arr);
            return out_obj;
        } else if (s == -1.0) {
            for (int r = 0; r < H; ++r) {
                double *dr = dst + r * W;
                for (int col = 0; col < W; ++col) dr[col] = src[(H - 1 - col) * W + r];
            }
            Py_DECREF(arr);
            return out_obj;
        }
    }

    // Reuse cached padded buffer (H+4) x (W+4), eliminating second buffer & page faults!
    const int PH = H + 4;
    const int PW = W + 4;
    if (g_pad_buf.size() < (size_t)PH * (size_t)PW) {
        g_pad_buf.resize((size_t)PH * (size_t)PW);
    }
    double *P = g_pad_buf.data();
    double *interior = P + 2 * PW + 2;

    // Copy src directly into interior of P
    for (int r = 0; r < H; ++r) {
        std::memcpy(interior + (size_t)r * PW, src + (size_t)r * W, (size_t)W * sizeof(double));
    }
    Py_DECREF(arr);

    // Filter rows (8x unrolled) and cols (SIMD) directly in-place in interior!
    filter_rows_mirror_8x(interior, H, W, PW);
    filter_cols_mirror_strided(interior, H, W, PW);

    // Fill 2-pixel mirror border (only left/right edges, then top/bottom 2 rows)
    const int lm2 = mirror_idx(-2, W), lm1 = mirror_idx(-1, W);
    const int rm0 = mirror_idx(W, W), rm1 = mirror_idx(W + 1, W);
    for (int r = 0; r < H; ++r) {
        double *prow = P + (size_t)(r + 2) * PW;
        prow[0] = prow[2 + lm2];
        prow[1] = prow[2 + lm1];
        prow[W + 2] = prow[2 + rm0];
        prow[W + 3] = prow[2 + rm1];
    }
    std::memcpy(P + 0 * PW, P + (size_t)(2 + mirror_idx(-2, H)) * PW, (size_t)PW * sizeof(double));
    std::memcpy(P + 1 * PW, P + (size_t)(2 + mirror_idx(-1, H)) * PW, (size_t)PW * sizeof(double));
    std::memcpy(P + (size_t)(H + 2) * PW, P + (size_t)(2 + mirror_idx(H, H)) * PW, (size_t)PW * sizeof(double));
    std::memcpy(P + (size_t)(H + 3) * PW, P + (size_t)(2 + mirror_idx(H + 1, H)) * PW, (size_t)PW * sizeof(double));

    const double cy = 0.5 * (H - 1);
    const double cx = 0.5 * (W - 1);
    const double off_y = cy - (c * cy + s * cx);
    const double off_x = cx - (-s * cy + c * cx);
    const double max_y = (double)(H - 1);
    const double max_x = (double)(W - 1);

    // Precompute exact valid [col_lo, col_hi) for every row!
    std::vector<int> row_lo(H), row_hi(H);
    for (int r = 0; r < H; ++r) {
        const double yb = c * r + off_y;
        const double xb = -s * r + off_x;
        double cl = 0.0, ch = (double)(W - 1);
        clip_interval(yb, s, 0.0, max_y, cl, ch);
        clip_interval(xb, c, 0.0, max_x, cl, ch);
        int lo = (int)std::ceil(cl - 1e-12);
        int hi = (int)std::floor(ch + 1e-12) + 1;
        if (lo < 0) lo = 0;
        if (hi > W) hi = W;
        // Shrink edge pixels carefully if rounding put them slightly out of [0, max]
        while (lo < hi) {
            double y = yb + s * lo, x = xb + c * lo;
            if (y >= 0.0 && y <= max_y && x >= 0.0 && x <= max_x) break;
            ++lo;
        }
        while (hi > lo) {
            double y = yb + s * (hi - 1), x = xb + c * (hi - 1);
            if (y >= 0.0 && y <= max_y && x >= 0.0 && x <= max_x) break;
            --hi;
        }
        row_lo[r] = lo;
        row_hi[r] = hi;
        double *drow = dst + (size_t)r * W;
        if (lo > 0) std::memset(drow, 0, (size_t)lo * sizeof(double));
        if (hi < W) std::memset(drow + hi, 0, (size_t)(W - hi) * sizeof(double));
    }

    // Tiled branchless 4x4 cubic B-spline interpolation!
    constexpr int TILE = 32;
    constexpr double ONE_SIXTH = 1.0 / 6.0;
    constexpr double TWO_THIRDS = 2.0 / 3.0;
    const double *__restrict__ Pc = P;

    for (int r0 = 0; r0 < H; r0 += TILE) {
        const int r1 = std::min(r0 + TILE, H);
        // Find bounding col range of this row strip
        int strip_lo = W, strip_hi = 0;
        for (int r = r0; r < r1; ++r) {
            if (row_lo[r] < row_hi[r]) {
                if (row_lo[r] < strip_lo) strip_lo = row_lo[r];
                if (row_hi[r] > strip_hi) strip_hi = row_hi[r];
            }
        }
        for (int c0 = strip_lo; c0 < strip_hi; c0 += TILE) {
            const int c1 = std::min(c0 + TILE, strip_hi);
            for (int r = r0; r < r1; ++r) {
                int lo = std::max(c0, row_lo[r]);
                int hi = std::min(c1, row_hi[r]);
                if (lo >= hi) continue;

                double *__restrict__ drow = dst + (size_t)r * W;
                double y = c * r + off_y + s * lo;
                double x = -s * r + off_x + c * lo;

                for (int col = lo; col < hi; ++col, y += s, x += c) {
                    const int iy = (int)y; // y >= 0 guaranteed! (int)y == floor(y)!
                    const int ix = (int)x; // x >= 0 guaranteed!
                    const double fy = y - (double)iy;
                    const double fx = x - (double)ix;

                    const double omy = 1.0 - fy;
                    const double wy0 = ONE_SIXTH * omy * omy * omy;
                    const double wy3 = ONE_SIXTH * fy * fy * fy;
                    const double wy1 = TWO_THIRDS - 0.5 * fy * fy * (2.0 - fy);
                    const double wy2 = 1.0 - wy0 - wy1 - wy3;

                    const double omx = 1.0 - fx;
                    const double wx0 = ONE_SIXTH * omx * omx * omx;
                    const double wx3 = ONE_SIXTH * fx * fx * fx;
                    const double wx1 = TWO_THIRDS - 0.5 * fx * fx * (2.0 - fx);
                    const double wx2 = 1.0 - wx0 - wx1 - wx3;

                    const double *p0 = Pc + (size_t)(iy + 1) * PW + (ix + 1);
                    const double *p1 = p0 + PW;
                    const double *p2 = p1 + PW;
                    const double *p3 = p2 + PW;

                    #if defined(__AVX2__)
                    __m256d vwx = _mm256_set_pd(wx3, wx2, wx1, wx0);
                    __m256d acc = _mm256_mul_pd(_mm256_loadu_pd(p0), _mm256_set1_pd(wy0));
                    acc = _mm256_fmadd_pd(_mm256_loadu_pd(p1), _mm256_set1_pd(wy1), acc);
                    acc = _mm256_fmadd_pd(_mm256_loadu_pd(p2), _mm256_set1_pd(wy2), acc);
                    acc = _mm256_fmadd_pd(_mm256_loadu_pd(p3), _mm256_set1_pd(wy3), acc);
                    __m256d prod = _mm256_mul_pd(acc, vwx);
                    __m128d lo2 = _mm256_castpd256_pd128(prod);
                    __m128d hi2 = _mm256_extractf128_pd(prod, 1);
                    __m128d sum2 = _mm_add_pd(lo2, hi2);
                    drow[col] = _mm_cvtsd_f64(_mm_add_sd(sum2, _mm_unpackhi_pd(sum2, sum2)));
                    #else
                    double v0 = wy0 * p0[0] + wy1 * p1[0] + wy2 * p2[0] + wy3 * p3[0];
                    double v1 = wy0 * p0[1] + wy1 * p1[1] + wy2 * p2[1] + wy3 * p3[1];
                    double v2 = wy0 * p0[2] + wy1 * p1[2] + wy2 * p2[2] + wy3 * p3[2];
                    double v3 = wy0 * p0[3] + wy1 * p1[3] + wy2 * p2[3] + wy3 * p3[3];
                    drow[col] = wx0 * v0 + wx1 * v1 + wx2 * v2 + wx3 * v3;
                    #endif
                }
            }
        }
    }

    return out_obj;
}

static PyMethodDef methods[] = {
    {"rotate_2d", py_rotate_2d, METH_VARARGS, "Fast 2D cubic B-spline rotation"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_rotate2d_fast",
    NULL,
    -1,
    methods
};

PyMODINIT_FUNC PyInit__rotate2d_fast(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
