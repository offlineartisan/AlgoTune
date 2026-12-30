#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <openblas/cblas.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

static inline uint64_t xorshift64(uint64_t& state) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

static inline double rand_u01(uint64_t& state) {
    return (double)(xorshift64(state) >> 11) * (1.0 / 9007199254740992.0);
}

static inline float dist2_f32(const float* __restrict__ a, const float* __restrict__ b, int D) {
    float s = 0.0f;
    for (int d = 0; d < D; ++d) {
        float diff = a[d] - b[d];
        s += diff * diff;
    }
    return s;
}

static void fix_empty_clusters(
    int N, int D, int K,
    const float* X,
    float* C,
    int32_t* assign,
    int* counts,
    const float* point_d2
) {
    for (int c = 0; c < K; ++c) {
        if (counts[c] > 0) continue;
        int best_i = -1;
        float best_d = -1.0f;
        for (int i = 0; i < N; ++i) {
            if (counts[assign[i]] > 1 && point_d2[i] > best_d) {
                best_d = point_d2[i];
                best_i = i;
            }
        }
        if (best_i == -1) {
            for (int i = 0; i < N; ++i) {
                if (counts[assign[i]] > 1) { best_i = i; break; }
            }
        }
        if (best_i != -1) {
            counts[assign[best_i]]--;
            assign[best_i] = c;
            counts[c] = 1;
            std::memcpy(C + (size_t)c * D, X + (size_t)best_i * D, (size_t)D * sizeof(float));
        }
    }
}

static std::vector<float> g_X, g_xnorm2, g_dots;

static PyObject* py_solve_vq(PyObject* self, PyObject* args) {
    PyObject* o_vecs = nullptr;
    int K = 0;
    if (!PyArg_ParseTuple(args, "Oi", &o_vecs, &K)) return nullptr;

    PyArrayObject* a_vecs = (PyArrayObject*)PyArray_FROM_OTF(o_vecs, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    if (!a_vecs) return nullptr;
    if (PyArray_NDIM(a_vecs) != 2) {
        Py_DECREF(a_vecs);
        PyErr_SetString(PyExc_ValueError, "vectors must be 2D");
        return nullptr;
    }

    const int N = (int)PyArray_DIM(a_vecs, 0);
    const int D = (int)PyArray_DIM(a_vecs, 1);
    const double* __restrict__ X64 = (const double*)PyArray_DATA(a_vecs);

    if (g_X.size() < (size_t)N * D) g_X.resize((size_t)N * D);
    if (g_xnorm2.size() < (size_t)N) g_xnorm2.resize(N);
    if (g_dots.size() < (size_t)N * K) g_dots.resize((size_t)N * K);

    float* __restrict__ X = g_X.data();
    float* __restrict__ x_norm2 = g_xnorm2.data();
    double total_x_norm2_f64 = 0.0;
    for (int i = 0; i < N; ++i) {
        const double* __restrict__ src = X64 + (size_t)i * D;
        float* __restrict__ dst = X + (size_t)i * D;
        double s64 = 0.0;
        for (int d = 0; d < D; ++d) {
            double v = src[d];
            dst[d] = (float)v;
            s64 += v * v;
        }
        x_norm2[i] = (float)s64;
        total_x_norm2_f64 += s64;
    }

    std::vector<float> C((size_t)K * D, 0.0f);
    uint64_t rng = 0x9e3779b97f4a7c15ULL ^ (uint64_t)N * 1315423911ULL ^ (uint64_t)K * 2654435761ULL;

    // 2. Fast BLAS-accelerated Greedy K-Means++ (N_TRIALS=4)
    int S_init = std::min(N, std::max(384, 18 * K));
    std::vector<float> Xinit((size_t)S_init * D);
    std::vector<float> init_norm2(S_init);
    if (S_init == N) {
        std::memcpy(Xinit.data(), X, (size_t)N * D * sizeof(float));
        std::memcpy(init_norm2.data(), x_norm2, (size_t)N * sizeof(float));
    } else {
        double step = (double)N / (double)S_init;
        for (int i = 0; i < S_init; ++i) {
            int idx = (int)(i * step);
            std::memcpy(Xinit.data() + (size_t)i * D, X + (size_t)idx * D, (size_t)D * sizeof(float));
            init_norm2[i] = x_norm2[idx];
        }
    }

    int first_pick = (int)(xorshift64(rng) % (uint64_t)S_init);
    std::memcpy(C.data(), Xinit.data() + (size_t)first_pick * D, (size_t)D * sizeof(float));

    std::vector<float> min_d2(S_init);
    double cur_pot = 0.0;
    for (int s = 0; s < S_init; ++s) {
        float d2 = dist2_f32(Xinit.data() + (size_t)s * D, C.data(), D);
        min_d2[s] = d2;
        cur_pot += (double)d2;
    }

    constexpr int N_TRIALS = 4;
    std::vector<float> cand_mat((size_t)N_TRIALS * D);
    std::vector<float> cand_dots((size_t)S_init * N_TRIALS);
    std::vector<float> trial_d2(S_init);
    std::vector<float> best_d2(S_init);

    for (int c = 1; c < K; ++c) {
        int cands[N_TRIALS];
        float c_n2[N_TRIALS];
        for (int t = 0; t < N_TRIALS; ++t) {
            int cand = (c + t) % S_init;
            if (cur_pot > 0.0) {
                double r = rand_u01(rng) * cur_pot;
                double acc = 0.0;
                for (int s = 0; s < S_init; ++s) {
                    acc += (double)min_d2[s];
                    if (acc >= r) { cand = s; break; }
                }
            }
            cands[t] = cand;
            c_n2[t] = init_norm2[cand];
            std::memcpy(cand_mat.data() + (size_t)t * D, Xinit.data() + (size_t)cand * D, (size_t)D * sizeof(float));
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    S_init, N_TRIALS, D, -2.0f, Xinit.data(), D, cand_mat.data(), D, 0.0f, cand_dots.data(), N_TRIALS);

        int best_cand = cands[0];
        double best_pot = std::numeric_limits<double>::infinity();
        for (int t = 0; t < N_TRIALS; ++t) {
            double pot = 0.0;
            float cn2 = c_n2[t];
            for (int s = 0; s < S_init; ++s) {
                float d2 = init_norm2[s] + cn2 + cand_dots[(size_t)s * N_TRIALS + t];
                if (d2 < 0.0f) d2 = 0.0f;
                float nd = (d2 < min_d2[s]) ? d2 : min_d2[s];
                trial_d2[s] = nd;
                pot += (double)nd;
            }
            if (pot < best_pot) {
                best_pot = pot;
                best_cand = cands[t];
                best_d2.swap(trial_d2);
            }
        }
        std::memcpy(C.data() + (size_t)c * D, Xinit.data() + (size_t)best_cand * D, (size_t)D * sizeof(float));
        min_d2.swap(best_d2);
        cur_pot = best_pot;
    }

    std::vector<float> c_norm2(K);
    std::vector<int> counts(K);
    std::vector<float> C_sum((size_t)K * D);

    // 3. Subsampled SGEMM Lloyd warm-start (S_sub = 48*K = 1584)
    int S_sub = std::min(N, std::max(1536, 48 * K));
    if (S_sub < N * 2 / 3) {
        std::vector<float> Xsub((size_t)S_sub * D);
        std::vector<float> sub_norm2(S_sub);
        double step = (double)N / (double)S_sub;
        for (int s = 0; s < S_sub; ++s) {
            int idx = (int)(s * step);
            std::memcpy(Xsub.data() + (size_t)s * D, X + (size_t)idx * D, (size_t)D * sizeof(float));
            sub_norm2[s] = x_norm2[idx];
        }
        float* dots = g_dots.data();
        std::vector<int32_t> sub_assign(S_sub, -1);
        std::vector<float> sub_d2(S_sub, 0.0f);
        double prev_obj = std::numeric_limits<double>::infinity();

        for (int iter = 0; iter < 14; ++iter) {
            for (int c = 0; c < K; ++c) {
                const float* cc = C.data() + (size_t)c * D;
                float s = 0.0f;
                for (int d = 0; d < D; ++d) s += cc[d] * cc[d];
                c_norm2[c] = 0.5f * s;
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        S_sub, K, D, 1.0f, Xsub.data(), D, C.data(), D, 0.0f, dots, K);

            int changed = 0;
            double obj = 0.0;
            std::fill(counts.begin(), counts.end(), 0);
            std::fill(C_sum.begin(), C_sum.end(), 0.0f);

            for (int i = 0; i < S_sub; ++i) {
                const float* __restrict__ di = dots + (size_t)i * K;
                int best_c = 0;
                float best_val = c_norm2[0] - di[0];
                for (int c = 1; c < K; ++c) {
                    float v = c_norm2[c] - di[c];
                    if (v < best_val) { best_val = v; best_c = c; }
                }
                if (sub_assign[i] != best_c) {
                    sub_assign[i] = best_c;
                    ++changed;
                }
                float d2 = sub_norm2[i] + 2.0f * best_val;
                sub_d2[i] = d2;
                obj += (double)d2;
                counts[best_c]++;
                float* __restrict__ cs = C_sum.data() + (size_t)best_c * D;
                const float* __restrict__ xi = Xsub.data() + (size_t)i * D;
                for (int d = 0; d < D; ++d) cs[d] += xi[d];
            }

            for (int c = 0; c < K; ++c) {
                if (counts[c] > 0) {
                    float inv = 1.0f / (float)counts[c];
                    float* __restrict__ dst = C.data() + (size_t)c * D;
                    const float* __restrict__ src = C_sum.data() + (size_t)c * D;
                    for (int d = 0; d < D; ++d) dst[d] = src[d] * inv;
                }
            }
            fix_empty_clusters(S_sub, D, K, Xsub.data(), C.data(), sub_assign.data(), counts.data(), sub_d2.data());
            if (iter >= 2 && (changed <= S_sub / 300 || (prev_obj - obj) <= 4e-4 * std::abs(prev_obj))) break;
            prev_obj = obj;
        }
    }

    // 4. Full-dataset SGEMM refinement (up to 4 iters, early stop at 5e-4 relative drop!)
    float* dots = g_dots.data();
    std::vector<int32_t> assign(N, -1);
    std::vector<float> pt_d2(N, 0.0f);
    double prev_obj = std::numeric_limits<double>::infinity();
    const int max_full_iters = (S_sub < N * 2 / 3) ? 4 : 20;

    for (int iter = 0; iter < max_full_iters; ++iter) {
        for (int c = 0; c < K; ++c) {
            const float* cc = C.data() + (size_t)c * D;
            float s = 0.0f;
            for (int d = 0; d < D; ++d) s += cc[d] * cc[d];
            c_norm2[c] = 0.5f * s;
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    N, K, D, 1.0f, X, D, C.data(), D, 0.0f, dots, K);

        int changed = 0;
        double obj = 0.0;
        std::fill(counts.begin(), counts.end(), 0);
        bool need_update = (iter + 1 < max_full_iters);
        if (need_update) std::fill(C_sum.begin(), C_sum.end(), 0.0f);

        for (int i = 0; i < N; ++i) {
            const float* __restrict__ di = dots + (size_t)i * K;
            int best_c = 0;
            float best_val = c_norm2[0] - di[0];
            for (int c = 1; c < K; ++c) {
                float v = c_norm2[c] - di[c];
                if (v < best_val) { best_val = v; best_c = c; }
            }
            if (assign[i] != best_c) {
                assign[i] = best_c;
                ++changed;
            }
            float d2 = x_norm2[i] + 2.0f * best_val;
            pt_d2[i] = d2;
            obj += (double)d2;
            counts[best_c]++;
            if (need_update) {
                float* __restrict__ cs = C_sum.data() + (size_t)best_c * D;
                const float* __restrict__ xi = X + (size_t)i * D;
                for (int d = 0; d < D; ++d) cs[d] += xi[d];
            }
        }

        bool any_empty = false;
        for (int c = 0; c < K; ++c) if (counts[c] == 0) { any_empty = true; break; }
        if (any_empty) {
            if (!need_update) {
                std::fill(C_sum.begin(), C_sum.end(), 0.0f);
                for (int i = 0; i < N; ++i) {
                    float* cs = C_sum.data() + (size_t)assign[i] * D;
                    const float* xi = X + (size_t)i * D;
                    for (int d = 0; d < D; ++d) cs[d] += xi[d];
                }
            }
            for (int c = 0; c < K; ++c) {
                if (counts[c] > 0) {
                    float inv = 1.0f / (float)counts[c];
                    float* dst = C.data() + (size_t)c * D;
                    const float* src = C_sum.data() + (size_t)c * D;
                    for (int d = 0; d < D; ++d) dst[d] = src[d] * inv;
                }
            }
            fix_empty_clusters(N, D, K, X, C.data(), assign.data(), counts.data(), pt_d2.data());
            continue;
        }
        if (need_update) {
            for (int c = 0; c < K; ++c) {
                float inv = 1.0f / (float)counts[c];
                float* __restrict__ dst = C.data() + (size_t)c * D;
                const float* __restrict__ src = C_sum.data() + (size_t)c * D;
                for (int d = 0; d < D; ++d) dst[d] = src[d] * inv;
            }
        }
        if (iter >= 1 && (changed == 0 || (prev_obj - obj) <= 5e-4 * std::abs(prev_obj))) break;
        prev_obj = obj;
    }

    // 5. Final exact float64 centroids + exact float64 MSE via algebraic identity!
    npy_intp c_dims[2] = { K, D };
    npy_intp a_dims[1] = { N };
    PyObject* py_C = PyArray_SimpleNew(2, c_dims, NPY_DOUBLE);
    PyObject* py_A = PyArray_SimpleNew(1, a_dims, NPY_INT32);
    double* __restrict__ C64 = (double*)PyArray_DATA((PyArrayObject*)py_C);
    int32_t* __restrict__ A_out = (int32_t*)PyArray_DATA((PyArrayObject*)py_A);
    std::memset(C64, 0, (size_t)K * D * sizeof(double));
    std::memcpy(A_out, assign.data(), (size_t)N * sizeof(int32_t));

    std::fill(counts.begin(), counts.end(), 0);
    for (int i = 0; i < N; ++i) {
        int c = A_out[i];
        counts[c]++;
        double* __restrict__ cd = C64 + (size_t)c * D;
        const double* __restrict__ xi = X64 + (size_t)i * D;
        for (int d = 0; d < D; ++d) cd[d] += xi[d];
    }
    double sum_nc_c2 = 0.0;
    for (int c = 0; c < K; ++c) {
        if (counts[c] > 0) {
            double inv = 1.0 / (double)counts[c];
            double* __restrict__ cd = C64 + (size_t)c * D;
            double c2 = 0.0;
            for (int d = 0; d < D; ++d) {
                double v = cd[d] * inv;
                cd[d] = v;
                c2 += v * v;
            }
            sum_nc_c2 += (double)counts[c] * c2;
        }
    }

    double total_err = total_x_norm2_f64 - sum_nc_c2;
    if (total_err < 1e-6 * total_x_norm2_f64 || total_err < 0.0) {
        total_err = 0.0;
        for (int i = 0; i < N; ++i) {
            const double* __restrict__ xi = X64 + (size_t)i * D;
            const double* __restrict__ cd = C64 + (size_t)A_out[i] * D;
            double e = 0.0;
            for (int d = 0; d < D; ++d) {
                double diff = xi[d] - cd[d];
                e += diff * diff;
            }
            total_err += e;
        }
    }
    double mse = total_err / (double)N;

    Py_DECREF(a_vecs);

    PyObject* out = PyDict_New();
    PyDict_SetItemString(out, "centroids", py_C);
    PyDict_SetItemString(out, "assignments", py_A);
    PyObject* py_mse = PyFloat_FromDouble(mse);
    PyDict_SetItemString(out, "quantization_error", py_mse);
    Py_DECREF(py_C);
    Py_DECREF(py_A);
    Py_DECREF(py_mse);
    return out;
}

static PyMethodDef Methods[] = {
    {"solve_vq", py_solve_vq, METH_VARARGS, "Fast BLAS Greedy K-Means++ + SGEMM VQ"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef mod = {
    PyModuleDef_HEAD_INIT, "_vq", nullptr, -1, Methods
};

} // namespace

PyMODINIT_FUNC PyInit__vq(void) {
    import_array();
    return PyModule_Create(&mod);
}
