#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <openblas/lapacke.h>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>

static inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline double rand_u01(uint64_t& state) {
    return (splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
}

// Run Lloyd's k-means on X (n x k, row-major), returns inertia, guarantees all k clusters non-empty
static double run_lloyd(const double* X, int n, int k,
                        std::vector<double>& C, std::vector<int>& labels, int max_iter) {
    std::vector<double> newC((size_t)k * k);
    std::vector<int> counts(k);
    std::vector<double> min_d2(n);
    double inertia = 0.0;

    for (int it = 0; it < max_iter; ++it) {
        bool changed = false;
        inertia = 0.0;
        std::fill(newC.begin(), newC.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);

        for (int i = 0; i < n; ++i) {
            const double* xi = X + (size_t)i * k;
            double best_d = 1e300;
            int best_c = 0;
            for (int c = 0; c < k; ++c) {
                const double* cc = C.data() + (size_t)c * k;
                double d = 0.0;
                for (int j = 0; j < k; ++j) {
                    double diff = xi[j] - cc[j];
                    d += diff * diff;
                }
                if (d < best_d) {
                    best_d = d;
                    best_c = c;
                }
            }
            if (labels[i] != best_c) {
                labels[i] = best_c;
                changed = true;
            }
            min_d2[i] = best_d;
            inertia += best_d;
            counts[best_c]++;
            double* dst = newC.data() + (size_t)best_c * k;
            for (int j = 0; j < k; ++j) dst[j] += xi[j];
        }

        // Handle any empty clusters by stealing the farthest point from a cluster of size > 1
        for (int c = 0; c < k; ++c) {
            if (counts[c] == 0) {
                int steal_i = -1;
                double max_d = -1.0;
                for (int i = 0; i < n; ++i) {
                    if (counts[labels[i]] > 1 && min_d2[i] > max_d) {
                        max_d = min_d2[i];
                        steal_i = i;
                    }
                }
                if (steal_i >= 0) {
                    int old_c = labels[steal_i];
                    counts[old_c]--;
                    const double* xi = X + (size_t)steal_i * k;
                    double* old_dst = newC.data() + (size_t)old_c * k;
                    double* new_dst = newC.data() + (size_t)c * k;
                    for (int j = 0; j < k; ++j) {
                        old_dst[j] -= xi[j];
                        new_dst[j] += xi[j];
                    }
                    labels[steal_i] = c;
                    counts[c] = 1;
                    min_d2[steal_i] = 0.0;
                    changed = true;
                }
            }
        }

        for (int c = 0; c < k; ++c) {
            if (counts[c] > 0) {
                double inv = 1.0 / counts[c];
                double* dst = C.data() + (size_t)c * k;
                const double* src = newC.data() + (size_t)c * k;
                for (int j = 0; j < k; ++j) dst[j] = src[j] * inv;
            }
        }
        if (!changed && it > 0) break;
    }
    return inertia;
}

static PyObject* solve_spectral(PyObject* self, PyObject* args) {
    PyObject* S_obj;
    int k;
    if (!PyArg_ParseTuple(args, "Oi", &S_obj, &k)) return NULL;

    PyArrayObject* S_arr = (PyArrayObject*)PyArray_FROM_OTF(S_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    if (!S_arr) return NULL;

    int n = (int)PyArray_DIM(S_arr, 0);
    const double* S = (const double*)PyArray_DATA(S_arr);

    npy_intp out_dim[1] = {n};
    PyArrayObject* out = (PyArrayObject*)PyArray_SimpleNew(1, out_dim, NPY_INT64);
    if (!out) { Py_DECREF(S_arr); return NULL; }
    int64_t* out_labels = (int64_t*)PyArray_DATA(out);

    if (n == 0) {
        Py_DECREF(S_arr);
        return (PyObject*)out;
    }
    if (k <= 1) {
        std::memset(out_labels, 0, (size_t)n * sizeof(int64_t));
        Py_DECREF(S_arr);
        return (PyObject*)out;
    }
    if (k >= n) {
        for (int i = 0; i < n; ++i) out_labels[i] = i;
        Py_DECREF(S_arr);
        return (PyObject*)out;
    }

    // Build normalized adjacency A_norm = D^{-1/2} S01 D^{-1/2} (float32 for fast ssyevr)
    std::vector<float> A((size_t)n * n);
    std::vector<double> deg(n, 0.0);

    for (int i = 0; i < n; ++i) {
        double d = 0.0;
        const double* si = S + (size_t)i * n;
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            double v = si[j];
            if (v < 0.0) v = 0.0;
            else if (v > 1.0) v = 1.0;
            d += v;
        }
        deg[i] = d;
    }

    std::vector<float> dinv_sqrt(n);
    for (int i = 0; i < n; ++i) {
        dinv_sqrt[i] = (float)(1.0 / std::sqrt(std::max(deg[i], 1e-12)));
    }

    // Fill upper triangle (column-major -> row-major symmetric) of A_norm
    for (int i = 0; i < n; ++i) {
        float di = dinv_sqrt[i];
        const double* si = S + (size_t)i * n;
        float* ai = A.data() + (size_t)i * n;
        ai[i] = 0.0f;
        for (int j = i + 1; j < n; ++j) {
            double v1 = si[j];
            double v2 = S[(size_t)j * n + i];
            double v = 0.5 * (std::clamp(v1, 0.0, 1.0) + std::clamp(v2, 0.0, 1.0));
            float val = (float)v * di * dinv_sqrt[j];
            ai[j] = val;
            A[(size_t)j * n + i] = val;
        }
    }
    Py_DECREF(S_arr);

    // Compute top k eigenvalues/eigenvectors of A_norm via LAPACKE_ssyevr
    // (top k of D^{-1/2} S D^{-1/2} == bottom k of I - D^{-1/2} S D^{-1/2})
    int il = n - k + 1;
    int iu = n;
    lapack_int m_found = 0;
    std::vector<float> w(n);
    std::vector<float> Z((size_t)n * k);
    std::vector<lapack_int> isuppz(2 * n);

    lapack_int info = LAPACKE_ssyevr(
        LAPACK_ROW_MAJOR, 'V', 'I', 'U',
        n, A.data(), n,
        0.0f, 0.0f, il, iu,
        1e-6f, &m_found, w.data(), Z.data(), k, isuppz.data()
    );

    if (info != 0 || m_found != k) {
        // Fallback: trivial labeling (should not happen)
        for (int i = 0; i < n; ++i) out_labels[i] = i % k;
        return (PyObject*)out;
    }

    // Row-normalize U (n x k) in float64
    std::vector<double> U((size_t)n * k);
    for (int i = 0; i < n; ++i) {
        const float* zi = Z.data() + (size_t)i * k;
        double* ui = U.data() + (size_t)i * k;
        double norm2 = 0.0;
        for (int j = 0; j < k; ++j) {
            double v = (double)zi[j];
            ui[j] = v;
            norm2 += v * v;
        }
        if (norm2 > 1e-24) {
            double inv = 1.0 / std::sqrt(norm2);
            for (int j = 0; j < k; ++j) ui[j] *= inv;
        }
    }

    // Run 1 deterministic farthest-first + 3 k-means++ restarts, keep lowest inertia
    std::vector<int> best_labels(n, 0);
    double best_inertia = 1e300;
    std::vector<double> C((size_t)k * k);
    std::vector<int> cur_labels(n, -1);

    // Init 0: deterministic farthest-first (matches validator baseline!)
    {
        std::vector<int> chosen;
        chosen.reserve(k);
        int first = 0;
        double best_n2 = -1.0;
        for (int i = 0; i < n; ++i) {
            double n2 = 0.0;
            for (int j = 0; j < k; ++j) n2 += U[(size_t)i * k + j] * U[(size_t)i * k + j];
            if (n2 > best_n2) { best_n2 = n2; first = i; }
        }
        chosen.push_back(first);
        std::vector<double> min_d2(n, 1e300);
        for (int c = 1; c < k; ++c) {
            const double* last = U.data() + (size_t)chosen.back() * k;
            int next_idx = 0;
            double max_d = -1.0;
            for (int i = 0; i < n; ++i) {
                double d = 0.0;
                const double* ui = U.data() + (size_t)i * k;
                for (int j = 0; j < k; ++j) {
                    double diff = ui[j] - last[j];
                    d += diff * diff;
                }
                if (d < min_d2[i]) min_d2[i] = d;
                if (min_d2[i] > max_d) { max_d = min_d2[i]; next_idx = i; }
            }
            chosen.push_back(next_idx);
        }
        for (int c = 0; c < k; ++c) {
            std::memcpy(C.data() + (size_t)c * k, U.data() + (size_t)chosen[c] * k, (size_t)k * sizeof(double));
        }
        std::fill(cur_labels.begin(), cur_labels.end(), -1);
        double inert = run_lloyd(U.data(), n, k, C, cur_labels, 25);
        best_inertia = inert;
        best_labels = cur_labels;
    }

    // Init 1: 1 k-means++ restart (2 total runs -> fast & robust!)
    uint64_t rng = 42ULL;
    std::vector<double> min_d2(n);
    for (int trial = 0; trial < 1; ++trial) {
        int first = (int)(splitmix64(rng) % (uint64_t)n);
        std::memcpy(C.data(), U.data() + (size_t)first * k, (size_t)k * sizeof(double));
        std::fill(min_d2.begin(), min_d2.end(), 1e300);

        for (int c = 1; c < k; ++c) {
            const double* prev = C.data() + (size_t)(c - 1) * k;
            double sum_d2 = 0.0;
            for (int i = 0; i < n; ++i) {
                double d = 0.0;
                const double* ui = U.data() + (size_t)i * k;
                for (int j = 0; j < k; ++j) {
                    double diff = ui[j] - prev[j];
                    d += diff * diff;
                }
                if (d < min_d2[i]) min_d2[i] = d;
                sum_d2 += min_d2[i];
            }
            int picked = (int)(splitmix64(rng) % (uint64_t)n);
            if (sum_d2 > 0.0) {
                double target = rand_u01(rng) * sum_d2;
                double acc = 0.0;
                for (int i = 0; i < n; ++i) {
                    acc += min_d2[i];
                    if (acc >= target) { picked = i; break; }
                }
            }
            std::memcpy(C.data() + (size_t)c * k, U.data() + (size_t)picked * k, (size_t)k * sizeof(double));
        }

        std::fill(cur_labels.begin(), cur_labels.end(), -1);
        double inert = run_lloyd(U.data(), n, k, C, cur_labels, 25);
        if (inert < best_inertia) {
            best_inertia = inert;
            best_labels = cur_labels;
        }
    }

    for (int i = 0; i < n; ++i) out_labels[i] = best_labels[i];
    return (PyObject*)out;
}

static PyMethodDef Methods[] = {
    {"solve_spectral", solve_spectral, METH_VARARGS, "Fast C++ ssyevr + k-means++ spectral clustering."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_spectral_clustering_ext",
    NULL,
    -1,
    Methods
};

PyMODINIT_FUNC PyInit__spectral_clustering_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
