#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

// Exact cubic B-spline mirror prefilter pole & gain (Unser 1993 / SciPy NI_SplineFilter1D)
static constexpr double POLE = -0.267949192431122706472553658494127633; // sqrt(3) - 2
static constexpr double GAIN = 6.0; // (1 - pole) * (1 - 1/pole) = 6.0

struct Tap1D {
    int i0, i1, i2, i3;
    double w0, w1, w2, w3;
};

static inline void precompute_taps(int in_len, int out_len, std::vector<Tap1D> &taps) {
    taps.resize(out_len);
    const double step = (out_len > 1) ? (double)(in_len - 1) / (double)(out_len - 1) : 1.0;

    auto mirror_idx = [in_len](int idx) -> int {
        if (in_len <= 1) return 0;
        const int len2 = 2 * (in_len - 1);
        if (idx < 0) idx = -idx;
        if (idx >= len2) idx %= len2;
        if (idx >= in_len) idx = len2 - idx;
        return idx;
    };

    for (int j = 0; j < out_len; ++j) {
        double c = (out_len > 1) ? (double)j * step : 0.0;
        if (c < 0.0 || c > (double)(in_len - 1)) {
            taps[j].w0 = taps[j].w1 = taps[j].w2 = taps[j].w3 = 0.0;
            taps[j].i0 = taps[j].i1 = taps[j].i2 = taps[j].i3 = 0;
            continue;
        }
        int ix = (int)std::floor(c);
        double t = c - (double)ix;
        if (ix >= in_len - 1) {
            ix = in_len - 1;
            t = 0.0;
        }
        double omt = 1.0 - t;
        double t2 = t * t;
        double t3 = t2 * t;
        taps[j].w0 = (omt * omt * omt) * (1.0 / 6.0);
        taps[j].w1 = (3.0 * t3 - 6.0 * t2 + 4.0) * (1.0 / 6.0);
        taps[j].w2 = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) * (1.0 / 6.0);
        taps[j].w3 = t3 * (1.0 / 6.0);
        taps[j].i0 = mirror_idx(ix - 1);
        taps[j].i1 = mirror_idx(ix);
        taps[j].i2 = mirror_idx(ix + 1);
        taps[j].i3 = mirror_idx(ix + 2);
    }
}

// Compute mirror-boundary initial causal value (exact match to SciPy NI_SplineFilter1D)
static inline double causal_init_mirror(const double *row, int n, const double *z_pow, int horizon) {
    if (horizon >= n) {
        // Exact finite-length mirror formula
        double zn = POLE;
        double iz = 1.0 / POLE;
        double z2n = std::pow(POLE, n - 1);
        double sum = row[0] + z2n * row[n - 1];
        z2n *= z2n;
        double zp = POLE;
        double z2n_inv = z2n;
        for (int k = 1; k < n - 1; ++k) {
            z2n_inv *= iz;
            sum += (zp + z2n_inv) * row[k];
            zp *= POLE;
        }
        return sum / (1.0 - z2n);
    } else {
        double sum = row[0];
        for (int k = 1; k < horizon; ++k) {
            sum += z_pow[k] * row[k];
        }
        return sum;
    }
}

// Static scratch workspace to avoid repeated allocations
static double *g_tmp = nullptr;
static size_t g_tmp_cap = 0;

static double *ensure_tmp(size_t count) {
    if (count > g_tmp_cap) {
        free(g_tmp);
        size_t cap = std::max(count, (size_t)1024 * 1024);
        if (posix_memalign((void **)&g_tmp, 64, cap * sizeof(double)) != 0) {
            g_tmp = nullptr;
            g_tmp_cap = 0;
            return nullptr;
        }
        g_tmp_cap = cap;
    }
    return g_tmp;
}

static PyObject *zoom_2d_cubic(PyObject *self, PyObject *args) {
    PyObject *img_obj;
    int out_h, out_w;
    if (!PyArg_ParseTuple(args, "Oii", &img_obj, &out_h, &out_w)) {
        return NULL;
    }

    PyArrayObject *arr = (PyArrayObject *)PyArray_FROM_OTF(img_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!arr) return NULL;
    if (PyArray_NDIM(arr) != 2) {
        Py_DECREF(arr);
        PyErr_SetString(PyExc_ValueError, "image must be 2D");
        return NULL;
    }

    const int in_h = (int)PyArray_DIM(arr, 0);
    const int in_w = (int)PyArray_DIM(arr, 1);

    npy_intp out_dims[2] = {out_h, out_w};
    PyArrayObject *out_arr = (PyArrayObject *)PyArray_EMPTY(2, out_dims, NPY_DOUBLE, 0);
    if (!out_arr) {
        Py_DECREF(arr);
        return NULL;
    }
    if (out_h == 0 || out_w == 0) {
        Py_DECREF(arr);
        return (PyObject *)out_arr;
    }

    const double *in_data = (const double *)PyArray_DATA(arr);
    double *out_data = (double *)PyArray_DATA(out_arr);

    double *tmp = ensure_tmp((size_t)in_h * (size_t)out_w);
    if (!tmp) {
        Py_DECREF(arr);
        Py_DECREF(out_arr);
        return PyErr_NoMemory();
    }

    // Horizon for double precision (|pole|^28 < 1e-16)
    constexpr int HORIZON = 30;
    double z_pow[HORIZON];
    z_pow[0] = 1.0;
    for (int k = 1; k < HORIZON; ++k) z_pow[k] = z_pow[k - 1] * POLE;

    const double anti_scale = POLE / (POLE * POLE - 1.0);

    // Precompute horizontal and vertical 1D cubic spline taps
    std::vector<Tap1D> h_taps, v_taps;
    precompute_taps(in_h, out_h, v_taps);
    precompute_taps(in_w, out_w, h_taps);

    // =========================================================================
    // STAGE 1: Horizontal cubic prefilter + horizontal resample -> tmp[in_h, out_w]
    // Process 4 rows at a time to hide IIR FMA dependency latency!
    // =========================================================================
    std::vector<double> cbuf_mem(4 * (in_w + 4));
    double *c0 = cbuf_mem.data() + 2;
    double *c1 = c0 + (in_w + 4);
    double *c2 = c1 + (in_w + 4);
    double *c3 = c2 + (in_w + 4);

    // Identify contiguous interior range for horizontal taps (no mirror needed!)
    int h_first_int = 0, h_last_int = out_w;
    while (h_first_int < out_w && (h_taps[h_first_int].i0 != h_taps[h_first_int].i1 - 1 ||
                                   h_taps[h_first_int].i2 != h_taps[h_first_int].i1 + 1 ||
                                   h_taps[h_first_int].i3 != h_taps[h_first_int].i1 + 2)) {
        h_first_int++;
    }
    while (h_last_int > h_first_int && (h_taps[h_last_int - 1].i0 != h_taps[h_last_int - 1].i1 - 1 ||
                                        h_taps[h_last_int - 1].i2 != h_taps[h_last_int - 1].i1 + 1 ||
                                        h_taps[h_last_int - 1].i3 != h_taps[h_last_int - 1].i1 + 2)) {
        h_last_int--;
    }

    int r = 0;
    if (in_w > HORIZON) {
        for (; r + 3 < in_h; r += 4) {
            const double *r0 = in_data + (size_t)r * in_w;
            const double *r1 = r0 + in_w;
            const double *r2 = r1 + in_w;
            const double *r3 = r2 + in_w;

            // Causal init (4 rows in parallel -> ILP)
            double s0 = r0[0], s1 = r1[0], s2 = r2[0], s3 = r3[0];
            for (int k = 1; k < HORIZON; ++k) {
                double zp = z_pow[k];
                s0 += zp * r0[k];
                s1 += zp * r1[k];
                s2 += zp * r2[k];
                s3 += zp * r3[k];
            }
            c0[0] = s0 * GAIN;
            c1[0] = s1 * GAIN;
            c2[0] = s2 * GAIN;
            c3[0] = s3 * GAIN;

            // Causal pass (4 independent chains hide 4-cycle FMA latency!)
            double p0 = c0[0], p1 = c1[0], p2 = c2[0], p3 = c3[0];
            for (int x = 1; x < in_w; ++x) {
                p0 = r0[x] * GAIN + POLE * p0; c0[x] = p0;
                p1 = r1[x] * GAIN + POLE * p1; c1[x] = p1;
                p2 = r2[x] * GAIN + POLE * p2; c2[x] = p2;
                p3 = r3[x] * GAIN + POLE * p3; c3[x] = p3;
            }

            // Anti-causal init (mirror)
            p0 = anti_scale * (c0[in_w - 1] + POLE * c0[in_w - 2]); c0[in_w - 1] = p0;
            p1 = anti_scale * (c1[in_w - 1] + POLE * c1[in_w - 2]); c1[in_w - 1] = p1;
            p2 = anti_scale * (c2[in_w - 1] + POLE * c2[in_w - 2]); c2[in_w - 1] = p2;
            p3 = anti_scale * (c3[in_w - 1] + POLE * c3[in_w - 2]); c3[in_w - 1] = p3;

            // Anti-causal pass
            for (int x = in_w - 2; x >= 0; --x) {
                p0 = POLE * (p0 - c0[x]); c0[x] = p0;
                p1 = POLE * (p1 - c1[x]); c1[x] = p1;
                p2 = POLE * (p2 - c2[x]); c2[x] = p2;
                p3 = POLE * (p3 - c3[x]); c3[x] = p3;
            }

            // Horizontal resample into tmp (4 rows)
            double *t0 = tmp + (size_t)r * out_w;
            double *t1 = t0 + out_w;
            double *t2 = t1 + out_w;
            double *t3 = t2 + out_w;

            for (int j = 0; j < h_first_int; ++j) {
                const Tap1D &tp = h_taps[j];
                t0[j] = tp.w0*c0[tp.i0] + tp.w1*c0[tp.i1] + tp.w2*c0[tp.i2] + tp.w3*c0[tp.i3];
                t1[j] = tp.w0*c1[tp.i0] + tp.w1*c1[tp.i1] + tp.w2*c1[tp.i2] + tp.w3*c1[tp.i3];
                t2[j] = tp.w0*c2[tp.i0] + tp.w1*c2[tp.i1] + tp.w2*c2[tp.i2] + tp.w3*c2[tp.i3];
                t3[j] = tp.w0*c3[tp.i0] + tp.w1*c3[tp.i1] + tp.w2*c3[tp.i2] + tp.w3*c3[tp.i3];
            }
            for (int j = h_first_int; j < h_last_int; ++j) {
                const Tap1D &tp = h_taps[j];
                const int b = tp.i0;
                t0[j] = tp.w0*c0[b] + tp.w1*c0[b+1] + tp.w2*c0[b+2] + tp.w3*c0[b+3];
                t1[j] = tp.w0*c1[b] + tp.w1*c1[b+1] + tp.w2*c1[b+2] + tp.w3*c1[b+3];
                t2[j] = tp.w0*c2[b] + tp.w1*c2[b+1] + tp.w2*c2[b+2] + tp.w3*c2[b+3];
                t3[j] = tp.w0*c3[b] + tp.w1*c3[b+1] + tp.w2*c3[b+2] + tp.w3*c3[b+3];
            }
            for (int j = h_last_int; j < out_w; ++j) {
                const Tap1D &tp = h_taps[j];
                t0[j] = tp.w0*c0[tp.i0] + tp.w1*c0[tp.i1] + tp.w2*c0[tp.i2] + tp.w3*c0[tp.i3];
                t1[j] = tp.w0*c1[tp.i0] + tp.w1*c1[tp.i1] + tp.w2*c1[tp.i2] + tp.w3*c1[tp.i3];
                t2[j] = tp.w0*c2[tp.i0] + tp.w1*c2[tp.i1] + tp.w2*c2[tp.i2] + tp.w3*c2[tp.i3];
                t3[j] = tp.w0*c3[tp.i0] + tp.w1*c3[tp.i1] + tp.w2*c3[tp.i2] + tp.w3*c3[tp.i3];
            }
        }
    }

    // Remaining rows (or small in_w <= HORIZON)
    for (; r < in_h; ++r) {
        const double *row = in_data + (size_t)r * in_w;
        if (in_w == 1) {
            c0[0] = row[0];
        } else {
            double s = causal_init_mirror(row, in_w, z_pow, HORIZON) * GAIN;
            c0[0] = s;
            for (int x = 1; x < in_w; ++x) {
                s = row[x] * GAIN + POLE * s;
                c0[x] = s;
            }
            s = anti_scale * (c0[in_w - 1] + POLE * c0[in_w - 2]);
            c0[in_w - 1] = s;
            for (int x = in_w - 2; x >= 0; --x) {
                s = POLE * (s - c0[x]);
                c0[x] = s;
            }
        }
        double *t0 = tmp + (size_t)r * out_w;
        for (int j = 0; j < out_w; ++j) {
            const Tap1D &tp = h_taps[j];
            t0[j] = tp.w0*c0[tp.i0] + tp.w1*c0[tp.i1] + tp.w2*c0[tp.i2] + tp.w3*c0[tp.i3];
        }
    }

    // =========================================================================
    // STAGE 2: Vertical cubic prefilter (in-place on tmp, 100% contiguous AVX-512!)
    // =========================================================================
    if (in_h > 1) {
        // Compute causal initial row into row 0 (need original row 0, so accumulate into a 1-row buffer)
        std::vector<double> init_row(out_w);
        if (in_h <= HORIZON) {
            double iz = 1.0 / POLE;
            double z2n = std::pow(POLE, in_h - 1);
            const double *row_first = tmp;
            const double *row_last = tmp + (size_t)(in_h - 1) * out_w;
            for (int j = 0; j < out_w; ++j) {
                init_row[j] = row_first[j] + z2n * row_last[j];
            }
            z2n *= z2n;
            double zp = POLE;
            double z2n_inv = z2n;
            for (int k = 1; k < in_h - 1; ++k) {
                z2n_inv *= iz;
                double w = zp + z2n_inv;
                const double *rk = tmp + (size_t)k * out_w;
                for (int j = 0; j < out_w; ++j) {
                    init_row[j] += w * rk[j];
                }
                zp *= POLE;
            }
            double inv_denom = GAIN / (1.0 - z2n);
            for (int j = 0; j < out_w; ++j) {
                tmp[j] = init_row[j] * inv_denom;
            }
        } else {
            for (int j = 0; j < out_w; ++j) init_row[j] = tmp[j];
            for (int k = 1; k < HORIZON; ++k) {
                double zp = z_pow[k];
                const double *rk = tmp + (size_t)k * out_w;
                for (int j = 0; j < out_w; ++j) {
                    init_row[j] += zp * rk[j];
                }
            }
            for (int j = 0; j < out_w; ++j) {
                tmp[j] = init_row[j] * GAIN;
            }
        }

        // Vertical causal pass (contiguous across out_w -> auto-vectorized AVX-512!)
        for (int i = 1; i < in_h; ++i) {
            const double *prev = tmp + (size_t)(i - 1) * out_w;
            double *cur = tmp + (size_t)i * out_w;
            for (int j = 0; j < out_w; ++j) {
                cur[j] = cur[j] * GAIN + POLE * prev[j];
            }
        }

        // Vertical anti-causal init (mirror)
        {
            double *last = tmp + (size_t)(in_h - 1) * out_w;
            const double *prev = tmp + (size_t)(in_h - 2) * out_w;
            for (int j = 0; j < out_w; ++j) {
                last[j] = anti_scale * (last[j] + POLE * prev[j]);
            }
        }

        // Vertical anti-causal pass
        for (int i = in_h - 2; i >= 0; --i) {
            const double *next = tmp + (size_t)(i + 1) * out_w;
            double *cur = tmp + (size_t)i * out_w;
            for (int j = 0; j < out_w; ++j) {
                cur[j] = POLE * (next[j] - cur[j]);
            }
        }
    }

    // =========================================================================
    // STAGE 3: Vertical 4-tap resample -> out_data[out_h, out_w] (100% AVX-512!)
    // =========================================================================
    for (int i = 0; i < out_h; ++i) {
        const Tap1D &tp = v_taps[i];
        const double w0 = tp.w0, w1 = tp.w1, w2 = tp.w2, w3 = tp.w3;
        const double *r0 = tmp + (size_t)tp.i0 * out_w;
        const double *r1 = tmp + (size_t)tp.i1 * out_w;
        const double *r2 = tmp + (size_t)tp.i2 * out_w;
        const double *r3 = tmp + (size_t)tp.i3 * out_w;
        double *dst = out_data + (size_t)i * out_w;
        for (int j = 0; j < out_w; ++j) {
            dst[j] = w0 * r0[j] + w1 * r1[j] + w2 * r2[j] + w3 * r3[j];
        }
    }

    Py_DECREF(arr);
    return (PyObject *)out_arr;
}

static PyMethodDef ZoomMethods[] = {
    {"zoom_2d_cubic", zoom_2d_cubic, METH_VARARGS, "Fast separable AVX-512 cubic spline 2D zoom"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef zoommodule = {
    PyModuleDef_HEAD_INIT,
    "_zoom_ext",
    NULL,
    -1,
    ZoomMethods
};

PyMODINIT_FUNC PyInit__zoom_ext(void) {
    import_array();
    return PyModule_Create(&zoommodule);
}
