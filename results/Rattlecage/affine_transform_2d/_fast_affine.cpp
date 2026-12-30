#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <immintrin.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <algorithm>

static constexpr double Z1 = -0.267949192431122706472553658494127633057; // sqrt(3) - 2

// 1D cubic B-spline prefilter with mirror boundary condition (in-place on strided or contiguous array)
static inline void prefilter_row_mirror(double * __restrict__ c, int n) {
    if (n <= 1) return;
    // Gain = 6.0 applied per dimension (we apply 36.0 once on the whole 2D array beforehand)
    // Causal initial value with mirror BC:
    // c+[0] = (1 / (1 - z1^(2n-2))) * (s[0] + z1^(n-1)*s[n-1] + sum_{k=1}^{n-2} (z1^k + z1^(2n-2-k)) * s[k])
    double sum = c[0];
    double zn = Z1;
    int horizon = (n < 34) ? n : 34;
    if (n <= 34) {
        double z2n2 = std::pow(Z1, 2 * n - 2);
        double iz = z2n2 / Z1;
        for (int k = 1; k < n - 1; ++k) {
            sum += (zn + iz) * c[k];
            zn *= Z1;
            iz /= Z1;
        }
        sum += zn * c[n - 1];
        c[0] = sum / (1.0 - z2n2);
    } else {
        for (int k = 1; k < horizon; ++k) {
            sum += zn * c[k];
            zn *= Z1;
        }
        c[0] = sum;
    }

    // Causal pass
    double prev = c[0];
    for (int i = 1; i < n; ++i) {
        prev = c[i] + Z1 * prev;
        c[i] = prev;
    }

    // Anti-causal initial value (mirror BC)
    const double init_scale = Z1 / (Z1 * Z1 - 1.0);
    c[n - 1] = init_scale * (c[n - 1] + Z1 * c[n - 2]);

    // Anti-causal pass
    double next = c[n - 1];
    for (int i = n - 2; i >= 0; --i) {
        next = Z1 * (next - c[i]);
        c[i] = next;
    }
}

// 4 rows at once to break FMA latency dependency chain on row pass!
static void prefilter_rows_4x(double * __restrict__ data, int H, int W) {
    if (W <= 1) return;
    int r = 0;
    if (W > 34) {
        const double init_scale = Z1 / (Z1 * Z1 - 1.0);
        for (; r + 4 <= H; r += 4) {
            double *r0 = data + (size_t)(r + 0) * W;
            double *r1 = data + (size_t)(r + 1) * W;
            double *r2 = data + (size_t)(r + 2) * W;
            double *r3 = data + (size_t)(r + 3) * W;

            double s0 = r0[0], s1 = r1[0], s2 = r2[0], s3 = r3[0];
            double zn = Z1;
            for (int k = 1; k < 34; ++k) {
                s0 += zn * r0[k];
                s1 += zn * r1[k];
                s2 += zn * r2[k];
                s3 += zn * r3[k];
                zn *= Z1;
            }
            r0[0] = s0; r1[0] = s1; r2[0] = s2; r3[0] = s3;

            double p0 = s0, p1 = s1, p2 = s2, p3 = s3;
            for (int i = 1; i < W; ++i) {
                p0 = r0[i] + Z1 * p0; r0[i] = p0;
                p1 = r1[i] + Z1 * p1; r1[i] = p1;
                p2 = r2[i] + Z1 * p2; r2[i] = p2;
                p3 = r3[i] + Z1 * p3; r3[i] = p3;
            }

            double n0 = init_scale * (r0[W - 1] + Z1 * r0[W - 2]); r0[W - 1] = n0;
            double n1 = init_scale * (r1[W - 1] + Z1 * r1[W - 2]); r1[W - 1] = n1;
            double n2 = init_scale * (r2[W - 1] + Z1 * r2[W - 2]); r2[W - 1] = n2;
            double n3 = init_scale * (r3[W - 1] + Z1 * r3[W - 2]); r3[W - 1] = n3;

            for (int i = W - 2; i >= 0; --i) {
                n0 = Z1 * (n0 - r0[i]); r0[i] = n0;
                n1 = Z1 * (n1 - r1[i]); r1[i] = n1;
                n2 = Z1 * (n2 - r2[i]); r2[i] = n2;
                n3 = Z1 * (n3 - r3[i]); r3[i] = n3;
            }
        }
    }
    for (; r < H; ++r) {
        prefilter_row_mirror(data + (size_t)r * W, W);
    }
}

// Column pass: 8-wide AVX-512 across contiguous columns!
static void prefilter_cols_avx512(double * __restrict__ data, int H, int W) {
    if (H <= 1) return;
    const double init_scale = Z1 / (Z1 * Z1 - 1.0);
    int c = 0;
#ifdef __AVX512F__
    if (H > 34) {
        const __m512d vz1 = _mm512_set1_pd(Z1);
        const __m512d vinit = _mm512_set1_pd(init_scale);
        for (; c + 8 <= W; c += 8) {
            __m512d sum = _mm512_loadu_pd(data + c);
            double zn = Z1;
            for (int k = 1; k < 34; ++k) {
                sum = _mm512_fmadd_pd(_mm512_set1_pd(zn), _mm512_loadu_pd(data + (size_t)k * W + c), sum);
                zn *= Z1;
            }
            _mm512_storeu_pd(data + c, sum);

            __m512d prev = sum;
            for (int r = 1; r < H; ++r) {
                double *ptr = data + (size_t)r * W + c;
                prev = _mm512_fmadd_pd(vz1, prev, _mm512_loadu_pd(ptr));
                _mm512_storeu_pd(ptr, prev);
            }

            __m512d last = _mm512_loadu_pd(data + (size_t)(H - 1) * W + c);
            __m512d prev_last = _mm512_loadu_pd(data + (size_t)(H - 2) * W + c);
            __m512d next = _mm512_mul_pd(vinit, _mm512_fmadd_pd(vz1, prev_last, last));
            _mm512_storeu_pd(data + (size_t)(H - 1) * W + c, next);

            for (int r = H - 2; r >= 0; --r) {
                double *ptr = data + (size_t)r * W + c;
                next = _mm512_mul_pd(vz1, _mm512_sub_pd(next, _mm512_loadu_pd(ptr)));
                _mm512_storeu_pd(ptr, next);
            }
        }
    }
#endif
    // Scalar tail for remaining columns (or small H <= 34)
    for (; c < W; ++c) {
        double sum = data[c];
        if (H <= 34) {
            double z2n2 = std::pow(Z1, 2 * H - 2);
            double zn = Z1;
            double iz = z2n2 / Z1;
            for (int k = 1; k < H - 1; ++k) {
                sum += (zn + iz) * data[(size_t)k * W + c];
                zn *= Z1;
                iz /= Z1;
            }
            sum += zn * data[(size_t)(H - 1) * W + c];
            data[c] = sum / (1.0 - z2n2);
        } else {
            double zn = Z1;
            for (int k = 1; k < 34; ++k) {
                sum += zn * data[(size_t)k * W + c];
                zn *= Z1;
            }
            data[c] = sum;
        }
        double prev = data[c];
        for (int r = 1; r < H; ++r) {
            prev = data[(size_t)r * W + c] + Z1 * prev;
            data[(size_t)r * W + c] = prev;
        }
        double next = init_scale * (data[(size_t)(H - 1) * W + c] + Z1 * data[(size_t)(H - 2) * W + c]);
        data[(size_t)(H - 1) * W + c] = next;
        for (int r = H - 2; r >= 0; --r) {
            next = Z1 * (next - data[(size_t)r * W + c]);
            data[(size_t)r * W + c] = next;
        }
    }
}

static inline int mirror_idx(int idx, int n) {
    if (n <= 1) return 0;
    while (idx < 0 || idx >= n) {
        if (idx < 0) idx = -idx;
        if (idx >= n) idx = 2 * n - 2 - idx;
    }
    return idx;
}

static PyObject *fast_affine_2d(PyObject *self, PyObject *args) {
    PyObject *img_obj, *mat_obj;
    if (!PyArg_ParseTuple(args, "OO", &img_obj, &mat_obj)) return NULL;

    PyArrayObject *img_arr = (PyArrayObject *)PyArray_FROM_OTF(
        img_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    PyArrayObject *mat_arr = (PyArrayObject *)PyArray_FROM_OTF(
        mat_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!img_arr || !mat_arr) {
        Py_XDECREF(img_arr); Py_XDECREF(mat_arr);
        return NULL;
    }

    if (PyArray_NDIM(img_arr) != 2 || PyArray_NDIM(mat_arr) != 2 ||
        PyArray_DIM(mat_arr, 0) != 2 || PyArray_DIM(mat_arr, 1) != 3) {
        Py_DECREF(img_arr); Py_DECREF(mat_arr);
        Py_RETURN_NONE;
    }

    int H = (int)PyArray_DIM(img_arr, 0);
    int W = (int)PyArray_DIM(img_arr, 1);
    if (H < 4 || W < 4) {
        Py_DECREF(img_arr); Py_DECREF(mat_arr);
        Py_RETURN_NONE;
    }

    const double *img = (const double *)PyArray_DATA(img_arr);
    const double *M = (const double *)PyArray_DATA(mat_arr);
    const double m00 = M[0], m01 = M[1], t0 = M[2];
    const double m10 = M[3], m11 = M[4], t1 = M[5];
    Py_DECREF(mat_arr);

    // 1. Allocate prefilter buffer and apply 36.0 gain + 2D cubic B-spline prefilter
    size_t hw = (size_t)H * (size_t)W;
    double *coeff = (double *)std::malloc(hw * sizeof(double));
    if (!coeff) { Py_DECREF(img_arr); return PyErr_NoMemory(); }

    size_t i = 0;
#ifdef __AVX512F__
    const __m512d v36 = _mm512_set1_pd(36.0);
    for (; i + 8 <= hw; i += 8) {
        _mm512_storeu_pd(coeff + i, _mm512_mul_pd(v36, _mm512_loadu_pd(img + i)));
    }
#endif
    for (; i < hw; ++i) coeff[i] = 36.0 * img[i];
    Py_DECREF(img_arr);

    prefilter_rows_4x(coeff, H, W);
    prefilter_cols_avx512(coeff, H, W);

    // 2. Pad by 2 pixels with mirror (reflect) BC into (H+4) x (W+4)
    const int PW = W + 4;
    const int PH = H + 4;
    double *pad = (double *)std::malloc((size_t)PH * (size_t)PW * sizeof(double));
    if (!pad) { std::free(coeff); return PyErr_NoMemory(); }

    for (int r = 0; r < H; ++r) {
        double *dst = pad + (size_t)(r + 2) * PW;
        const double *src = coeff + (size_t)r * W;
        dst[0] = src[2];
        dst[1] = src[1];
        std::memcpy(dst + 2, src, (size_t)W * sizeof(double));
        dst[W + 2] = src[W - 2];
        dst[W + 3] = src[W - 3];
    }
    std::memcpy(pad + (size_t)0 * PW, pad + (size_t)4 * PW, (size_t)PW * sizeof(double));
    std::memcpy(pad + (size_t)1 * PW, pad + (size_t)3 * PW, (size_t)PW * sizeof(double));
    std::memcpy(pad + (size_t)(H + 2) * PW, pad + (size_t)(H) * PW, (size_t)PW * sizeof(double));
    std::memcpy(pad + (size_t)(H + 3) * PW, pad + (size_t)(H - 1) * PW, (size_t)PW * sizeof(double));
    std::free(coeff);

    // 3. Allocate output image and resample with exact row bounds + AVX2 4x4 FMA
    npy_intp out_dims[2] = {H, W};
    PyArrayObject *out_arr = (PyArrayObject *)PyArray_SimpleNew(2, out_dims, NPY_DOUBLE);
    if (!out_arr) { std::free(pad); return NULL; }
    double *out = (double *)PyArray_DATA(out_arr);

    const double max_x = (double)(H - 1);
    const double max_y = (double)(W - 1);
    const double inv6 = 1.0 / 6.0;

    for (int r = 0; r < H; ++r) {
        double *out_row = out + (size_t)r * W;
        double bx = m00 * (double)r + t0;
        double by = m10 * (double)r + t1;

        // Compute valid c interval [c_start, c_end] where 0 <= bx + m01*c <= max_x and 0 <= by + m11*c <= max_y
        double lo = 0.0, hi = (double)(W - 1);
        auto clip_interval = [&](double b, double slope, double hi_val) -> bool {
            if (slope > 0.0) {
                double l = -b / slope;
                double u = (hi_val - b) / slope;
                if (l > lo) lo = l;
                if (u < hi) hi = u;
            } else if (slope < 0.0) {
                double l = (hi_val - b) / slope;
                double u = -b / slope;
                if (l > lo) lo = l;
                if (u < hi) hi = u;
            } else {
                if (b < 0.0 || b > hi_val) return false;
            }
            return lo <= hi;
        };

        if (!clip_interval(bx, m01, max_x) || !clip_interval(by, m11, max_y)) {
            std::memset(out_row, 0, (size_t)W * sizeof(double));
            continue;
        }

        int c_start = (int)std::ceil(lo - 1e-12);
        int c_end   = (int)std::floor(hi + 1e-12);
        if (c_start < 0) c_start = 0;
        if (c_end >= W) c_end = W - 1;
        if (c_start > c_end) {
            std::memset(out_row, 0, (size_t)W * sizeof(double));
            continue;
        }
        if (c_start > 0) {
            std::memset(out_row, 0, (size_t)c_start * sizeof(double));
        }
        if (c_end + 1 < W) {
            std::memset(out_row + c_end + 1, 0, (size_t)(W - 1 - c_end) * sizeof(double));
        }

        for (int c = c_start; c <= c_end; ++c) {
            double x = bx + m01 * (double)c;
            double y = by + m11 * (double)c;
            if (x < 0.0 || x > max_x || y < 0.0 || y > max_y) {
                out_row[c] = 0.0;
                continue;
            }
            int ix = (int)x; // x >= 0 so truncation == floor
            int iy = (int)y;
            double fx = x - (double)ix;
            double fy = y - (double)iy;
            double omx = 1.0 - fx;
            double omy = 1.0 - fy;

            double wx0 = omx * omx * omx * inv6;
            double wx3 = fx * fx * fx * inv6;
            double wx1 = (2.0 / 3.0) - 0.5 * fx * fx * (2.0 - fx);
            double wx2 = 1.0 - wx0 - wx1 - wx3;

            double wy0 = omy * omy * omy * inv6;
            double wy3 = fy * fy * fy * inv6;
            double wy1 = (2.0 / 3.0) - 0.5 * fy * fy * (2.0 - fy);
            double wy2 = 1.0 - wy0 - wy1 - wy3;

            // Padded indices: row ix+1..ix+4, col iy+1..iy+4
            const double *p0 = pad + (size_t)(ix + 1) * PW + (iy + 1);
            const double *p1 = p0 + PW;
            const double *p2 = p1 + PW;
            const double *p3 = p2 + PW;

#ifdef __AVX2__
            __m256d acc = _mm256_mul_pd(_mm256_set1_pd(wx0), _mm256_loadu_pd(p0));
            acc = _mm256_fmadd_pd(_mm256_set1_pd(wx1), _mm256_loadu_pd(p1), acc);
            acc = _mm256_fmadd_pd(_mm256_set1_pd(wx2), _mm256_loadu_pd(p2), acc);
            acc = _mm256_fmadd_pd(_mm256_set1_pd(wx3), _mm256_loadu_pd(p3), acc);
            __m256d vwy = _mm256_set_pd(wy3, wy2, wy1, wy0);
            __m256d prod = _mm256_mul_pd(acc, vwy);
            __m128d lo2 = _mm256_castpd256_pd128(prod);
            __m128d hi2 = _mm256_extractf128_pd(prod, 1);
            __m128d s2 = _mm_add_pd(lo2, hi2);
            double val = _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
            out_row[c] = val;
#else
            double v0 = wx0 * p0[0] + wx1 * p1[0] + wx2 * p2[0] + wx3 * p3[0];
            double v1 = wx0 * p0[1] + wx1 * p1[1] + wx2 * p2[1] + wx3 * p3[1];
            double v2 = wx0 * p0[2] + wx1 * p1[2] + wx2 * p2[2] + wx3 * p3[2];
            double v3 = wx0 * p0[3] + wx1 * p1[3] + wx2 * p2[3] + wx3 * p3[3];
            out_row[c] = wy0 * v0 + wy1 * v1 + wy2 * v2 + wy3 * v3;
#endif
        }
    }

    std::free(pad);
    return (PyObject *)out_arr;
}

static PyMethodDef Methods[] = {
    {"affine_transform_2d", fast_affine_2d, METH_VARARGS, "Fast AVX-512 cubic spline 2D affine transform"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_fast_affine", NULL, -1, Methods
};

PyMODINIT_FUNC PyInit__fast_affine(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
