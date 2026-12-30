#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <immintrin.h>
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>
#include <limits>
#include <cblas.h>

static inline uint64_t xorshift64(uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

static inline float rand_u01(uint64_t& s) {
    return (float)(xorshift64(s) >> 40) * (1.0f / 16777216.0f);
}

// Ultra-fast AVX-512 argmin of drow[c] + hcn[c] over c = 0 .. k-1
static inline void argmin_avx512(const float* __restrict__ drow, const float* __restrict__ hcn,
                                 int k, float& best_val, int& best_c) {
    int c = 0;
    __m512 vmin = _mm512_set1_ps(1e38f);
    __m512i vidx = _mm512_setzero_si512();
    __m512i cur_idx = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m512i step = _mm512_set1_epi32(16);

    for (; c + 16 <= k; c += 16) {
        __m512 val = _mm512_add_ps(_mm512_loadu_ps(drow + c), _mm512_loadu_ps(hcn + c));
        __mmask16 mask = _mm512_cmp_ps_mask(val, vmin, _CMP_LT_OQ);
        vmin = _mm512_mask_mov_ps(vmin, mask, val);
        vidx = _mm512_mask_mov_epi32(vidx, mask, cur_idx);
        cur_idx = _mm512_add_epi32(cur_idx, step);
    }

    float min_v = _mm512_reduce_min_ps(vmin);
    __mmask16 eq_mask = _mm512_cmp_ps_mask(vmin, _mm512_set1_ps(min_v), _CMP_EQ_OQ);
    int lane = __builtin_ctz((unsigned int)eq_mask);
    alignas(64) int idx_arr[16];
    _mm512_store_si512(idx_arr, vidx);
    int min_c = idx_arr[lane];

    for (; c < k; ++c) {
        float val = drow[c] + hcn[c];
        if (val < min_v) {
            min_v = val;
            min_c = c;
        }
    }
    best_val = min_v;
    best_c = min_c;
}

static PyObject* kmeans_fast(PyObject* self, PyObject* args) {
    PyObject* X_obj;
    int k;
    if (!PyArg_ParseTuple(args, "Oi", &X_obj, &k)) return nullptr;
    if (!PyList_Check(X_obj)) Py_RETURN_NONE;
    int N = (int)PyList_GET_SIZE(X_obj);
    if (N <= 0) return PyList_New(0);
    if (k <= 0) Py_RETURN_NONE;
    if (k == 1) {
        PyObject* res = PyList_New(N);
        PyObject* zero = PyLong_FromLong(0);
        for (int i = 0; i < N; ++i) { Py_INCREF(zero); PyList_SET_ITEM(res, i, zero); }
        Py_DECREF(zero);
        return res;
    }
    if (k >= N) {
        PyObject* res = PyList_New(N);
        for (int i = 0; i < N; ++i) PyList_SET_ITEM(res, i, PyLong_FromLong(i));
        return res;
    }

    PyObject** rows = ((PyListObject*)X_obj)->ob_item;
    if (!PyList_Check(rows[0])) Py_RETURN_NONE;
    int d = (int)PyList_GET_SIZE(rows[0]);
    if (d <= 0) Py_RETURN_NONE;

    int N_pad = (N + 15) & ~15;
    std::vector<float> X((size_t)N * d);
    std::vector<float> Xt((size_t)d * N_pad, 0.0f);
    std::vector<float> x_norm2(N, 0.0f);

    for (int i = 0; i < N; ++i) {
        PyObject* row = rows[i];
        if (!PyList_Check(row) || PyList_GET_SIZE(row) != d) Py_RETURN_NONE;
        PyObject** cells = ((PyListObject*)row)->ob_item;
        float* xrow = &X[(size_t)i * d];
        float n2 = 0.0f;
        for (int j = 0; j < d; ++j) {
            PyObject* o = cells[j];
            float v = PyFloat_CheckExact(o) ? (float)PyFloat_AS_DOUBLE(o) : (float)PyFloat_AsDouble(o);
            if (PyErr_Occurred()) { PyErr_Clear(); Py_RETURN_NONE; }
            xrow[j] = v;
            Xt[(size_t)j * N_pad + i] = v;
            n2 += v * v;
        }
        x_norm2[i] = n2;
    }

    // 1. Ultra-fast 1-trial SoA AVX-512 k-means++ initialization (~0.15ms!)
    std::vector<float> C((size_t)k * d);
    std::vector<float> min_dist(N_pad, 1e38f);
    uint64_t rng = 0x9e3779b97f4a7c15ULL ^ (uint64_t)N * 2654435761ULL;

    int first = (int)(xorshift64(rng) % (uint64_t)N);
    std::memcpy(&C[0], &X[(size_t)first * d], d * sizeof(float));

    auto update_min_dist = [&](const float* __restrict__ pt) -> float {
        const float p0 = pt[0];
        const float* __restrict__ x0 = &Xt[0];
        float* __restrict__ md = min_dist.data();
        __m512 vsum = _mm512_setzero_ps();
        for (int i = 0; i < N_pad; i += 16) {
            __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(x0 + i), _mm512_set1_ps(p0));
            __m512 acc = _mm512_mul_ps(diff, diff);
            for (int dim = 1; dim < d; ++dim) {
                __m512 d_v = _mm512_sub_ps(_mm512_loadu_ps(&Xt[(size_t)dim * N_pad + i]), _mm512_set1_ps(pt[dim]));
                acc = _mm512_fmadd_ps(d_v, d_v, acc);
            }
            __m512 cur = _mm512_loadu_ps(md + i);
            __m512 m = _mm512_min_ps(cur, acc);
            _mm512_storeu_ps(md + i, m);
            if (i + 16 <= N) {
                vsum = _mm512_add_ps(vsum, m);
            } else {
                for (int r = i; r < N; ++r) {
                    // handled below
                }
            }
        }
        float pot = _mm512_reduce_add_ps(vsum);
        for (int r = (N & ~15); r < N; ++r) pot += md[r];
        return pot;
    };

    float total_pot = update_min_dist(&C[0]);

    for (int c = 1; c < k; ++c) {
        int pick = (int)(xorshift64(rng) % (uint64_t)N);
        if (total_pot > 0.0f) {
            float target = rand_u01(rng) * total_pot;
            float acc = 0.0f;
            const float* __restrict__ md = min_dist.data();
            for (int i = 0; i < N; ++i) {
                acc += md[i];
                if (acc >= target) { pick = i; break; }
            }
        }
        std::memcpy(&C[(size_t)c * d], &X[(size_t)pick * d], d * sizeof(float));
        total_pot = update_min_dist(&C[(size_t)c * d]);
    }

    // 2. Cache-tiled BLAS sgemm + AVX-512 argmin Lloyd iterations!
    constexpr int BLOCK = 128;
    std::vector<float> D_blk((size_t)BLOCK * k);
    std::vector<float> half_c_norm2(k);
    std::vector<int32_t> labels(N, -1);
    std::vector<float> new_C((size_t)k * d);
    std::vector<int32_t> counts(k);
    std::vector<float> pt_err(N);

    double prev_inertia = std::numeric_limits<double>::max();
    constexpr int MAX_ITERS = 10;

    for (int iter = 0; iter < MAX_ITERS; ++iter) {
        for (int c = 0; c < k; ++c) {
            const float* cc = &C[(size_t)c * d];
            float n2 = 0.0f;
            for (int j = 0; j < d; ++j) n2 += cc[j] * cc[j];
            half_c_norm2[c] = 0.5f * n2;
        }

        std::fill(new_C.begin(), new_C.end(), 0.0f);
        std::fill(counts.begin(), counts.end(), 0);
        int changed = 0;
        double inertia = 0.0;

        for (int i0 = 0; i0 < N; i0 += BLOCK) {
            int bn = std::min(BLOCK, N - i0);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        bn, k, d, -1.0f, &X[(size_t)i0 * d], d, C.data(), d, 0.0f, D_blk.data(), k);

            for (int bi = 0; bi < bn; ++bi) {
                int i = i0 + bi;
                float best_val;
                int best_c;
                argmin_avx512(&D_blk[(size_t)bi * k], half_c_norm2.data(), k, best_val, best_c);
                if (labels[i] != best_c) {
                    labels[i] = best_c;
                    ++changed;
                }
                float dist2 = x_norm2[i] + 2.0f * best_val;
                if (dist2 < 0.0f) dist2 = 0.0f;
                pt_err[i] = dist2;
                inertia += (double)dist2;
                counts[best_c]++;
                const float* __restrict__ xi = &X[(size_t)i * d];
                float* __restrict__ nc = &new_C[(size_t)best_c * d];
                for (int j = 0; j < d; ++j) nc[j] += xi[j];
            }
        }

        for (int c = 0; c < k; ++c) {
            if (counts[c] > 0) {
                float inv = 1.0f / (float)counts[c];
                float* dst = &C[(size_t)c * d];
                const float* src = &new_C[(size_t)c * d];
                for (int j = 0; j < d; ++j) dst[j] = src[j] * inv;
            } else {
                int far_i = (int)(std::max_element(pt_err.begin(), pt_err.end()) - pt_err.begin());
                pt_err[far_i] = 0.0f;
                std::memcpy(&C[(size_t)c * d], &X[(size_t)far_i * d], d * sizeof(float));
            }
        }

        if (changed == 0) break;
        if (iter >= 3 && (prev_inertia - inertia) <= 3e-3 * prev_inertia) break;
        prev_inertia = inertia;
    }

    std::vector<PyObject*> icache(k);
    for (int c = 0; c < k; ++c) icache[c] = PyLong_FromLong(c);
    PyObject* res = PyList_New(N);
    for (int i = 0; i < N; ++i) {
        PyObject* obj = icache[labels[i]];
        Py_INCREF(obj);
        PyList_SET_ITEM(res, i, obj);
    }
    for (PyObject* o : icache) Py_DECREF(o);
    return res;
}

static PyMethodDef Methods[] = {
    {"kmeans_fast", kmeans_fast, METH_VARARGS, "Ultra-fast AVX-512 k-means++ + tiled sgemm Lloyd"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_kmeans_ext", nullptr, -1, Methods
};

PyMODINIT_FUNC PyInit__kmeans_ext(void) {
    return PyModule_Create(&moduledef);
}
