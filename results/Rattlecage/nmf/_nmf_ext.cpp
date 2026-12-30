#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>
#include <cblas.h>

extern "C" {
void ssyevd_(const char* jobz, const char* uplo, const int* n, float* a, const int* lda,
             float* w, float* work, const int* lwork, int* iwork, const int* liwork, int* info);
}

static inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static PyObject* nmf_fast(PyObject* self, PyObject* args) {
    PyObject* X_obj;
    int r;
    if (!PyArg_ParseTuple(args, "Oi", &X_obj, &r)) return nullptr;
    if (!PyList_Check(X_obj)) Py_RETURN_NONE;
    int m = (int)PyList_GET_SIZE(X_obj);
    if (m <= 0 || r <= 0) Py_RETURN_NONE;

    PyObject** rows = ((PyListObject*)X_obj)->ob_item;
    if (!PyList_Check(rows[0])) Py_RETURN_NONE;
    int k = (int)PyList_GET_SIZE(rows[0]);
    if (k <= 0) Py_RETURN_NONE;

    // Parse X into row-major float X[m * k]
    std::vector<float> X((size_t)m * k);
    double x_sum = 0.0;
    double x_norm2 = 0.0;
    for (int i = 0; i < m; ++i) {
        PyObject* row = rows[i];
        if (!PyList_Check(row) || PyList_GET_SIZE(row) != k) Py_RETURN_NONE;
        PyObject** cells = ((PyListObject*)row)->ob_item;
        float* xrow = &X[(size_t)i * k];
        for (int j = 0; j < k; ++j) {
            PyObject* o = cells[j];
            float v = PyFloat_CheckExact(o) ? (float)PyFloat_AS_DOUBLE(o) : (float)PyFloat_AsDouble(o);
            if (PyErr_Occurred() || v < -1e-6f) { PyErr_Clear(); Py_RETURN_NONE; }
            if (v < 0.0f) v = 0.0f;
            xrow[j] = v;
            x_sum += (double)v;
            x_norm2 += (double)v * (double)v;
        }
    }

    float avg_x = (float)(x_sum / ((double)m * k));
    if (avg_x == 0.0f) {
        PyObject* Wl = PyList_New(m);
        PyObject* Hl = PyList_New(r);
        PyObject* z = PyFloat_FromDouble(0.0);
        for (int i = 0; i < m; ++i) {
            PyObject* row = PyList_New(r);
            for (int j = 0; j < r; ++j) { Py_INCREF(z); PyList_SET_ITEM(row, j, z); }
            PyList_SET_ITEM(Wl, i, row);
        }
        for (int i = 0; i < r; ++i) {
            PyObject* row = PyList_New(k);
            for (int j = 0; j < k; ++j) { Py_INCREF(z); PyList_SET_ITEM(row, j, z); }
            PyList_SET_ITEM(Hl, i, row);
        }
        Py_DECREF(z);
        return Py_BuildValue("(NN)", Wl, Hl);
    }

    // W is stored COL-MAJOR (r columns of length m): W[q * m + i] = W_{i, q}
    // H is stored ROW-MAJOR (r rows of length k):    H[q * k + j] = H_{q, j}
    std::vector<float> W((size_t)r * m, 0.0f);
    std::vector<float> H((size_t)r * k, 0.0f);

    // 1. Fast Gram-SVD NNDSVDa Initialization!
    int s_min = std::min(m, k);
    int svd_r = std::min(r, s_min);
    bool svd_ok = false;

    if (k <= m) {
        // Gram G = X^T X (k x k)
        std::vector<float> G((size_t)k * k, 0.0f);
        cblas_ssyrk(CblasColMajor, CblasUpper, CblasNoTrans, k, m, 1.0f, X.data(), k, 0.0f, G.data(), k);
        // Wait: X is row-major m x k = col-major k x m (lda = k).
        // So X_col * X_col^T = X_row^T * X_row (k x k)! Exact!
        std::vector<float> eigvals(k);
        float wk_q;
        int iwk_q, lwork = -1, liwork = -1, info = 0;
        ssyevd_("V", "U", &k, G.data(), &k, eigvals.data(), &wk_q, &lwork, &iwk_q, &liwork, &info);
        lwork = std::max(1, (int)wk_q);
        liwork = std::max(1, iwk_q);
        std::vector<float> work(lwork);
        std::vector<int> iwork(liwork);
        ssyevd_("V", "U", &k, G.data(), &k, eigvals.data(), work.data(), &lwork, iwork.data(), &liwork, &info);
        if (info == 0) {
            // Top svd_r eigenvectors are columns k-1, k-2, ..., k-svd_r of G (col-major)
            std::vector<float> Vr((size_t)k * svd_r);
            std::vector<float> sig(svd_r);
            for (int q = 0; q < svd_r; ++q) {
                int col = k - 1 - q;
                sig[q] = std::sqrt(std::max(eigvals[col], 0.0f));
                std::memcpy(&Vr[(size_t)q * k], &G[(size_t)col * k], k * sizeof(float));
            }
            // Ur = X @ Vr -> store col-major (svd_r cols of length m):
            // In ColMajor: Ur (m x svd_r) = X_row (m x k) * Vr_col (k x svd_r)
            // Note X_col is k x m, so X_col^T * Vr_col = (m x k) * (k x svd_r) = m x svd_r col-major!
            std::vector<float> Ur((size_t)svd_r * m);
            cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans, m, svd_r, k,
                        1.0f, X.data(), k, Vr.data(), k, 0.0f, Ur.data(), m);
            for (int q = 0; q < svd_r; ++q) {
                float inv_s = (sig[q] > 1e-12f) ? (1.0f / sig[q]) : 0.0f;
                float* uq = &Ur[(size_t)q * m];
                for (int i = 0; i < m; ++i) uq[i] *= inv_s;
            }

            // NNDSVDa construction
            float fill_val = avg_x * 0.01f;
            {
                float s0 = std::sqrt(sig[0]);
                const float* u0 = &Ur[0];
                const float* v0 = &Vr[0];
                float* w0 = &W[0];
                float* h0 = &H[0];
                for (int i = 0; i < m; ++i) w0[i] = std::max(s0 * std::fabs(u0[i]), fill_val);
                for (int j = 0; j < k; ++j) h0[j] = std::max(s0 * std::fabs(v0[j]), fill_val);
            }
            for (int q = 1; q < svd_r; ++q) {
                const float* uq = &Ur[(size_t)q * m];
                const float* vq = &Vr[(size_t)q * k];
                float up_n = 0.0f, un_n = 0.0f, vp_n = 0.0f, vn_n = 0.0f;
                for (int i = 0; i < m; ++i) {
                    if (uq[i] > 0.0f) up_n += uq[i] * uq[i];
                    else un_n += uq[i] * uq[i];
                }
                for (int j = 0; j < k; ++j) {
                    if (vq[j] > 0.0f) vp_n += vq[j] * vq[j];
                    else vn_n += vq[j] * vq[j];
                }
                up_n = std::sqrt(up_n); un_n = std::sqrt(un_n);
                vp_n = std::sqrt(vp_n); vn_n = std::sqrt(vn_n);
                float mp = up_n * vp_n;
                float mn = un_n * vn_n;
                float* wq = &W[(size_t)q * m];
                float* hq = &H[(size_t)q * k];
                if (mp >= mn && mp > 1e-12f) {
                    float scale_w = std::sqrt(sig[q] * mp) / up_n;
                    float scale_h = std::sqrt(sig[q] * mp) / vp_n;
                    for (int i = 0; i < m; ++i) wq[i] = (uq[i] > 0.0f) ? (uq[i] * scale_w) : fill_val;
                    for (int j = 0; j < k; ++j) hq[j] = (vq[j] > 0.0f) ? (vq[j] * scale_h) : fill_val;
                } else if (mn > 1e-12f) {
                    float scale_w = std::sqrt(sig[q] * mn) / un_n;
                    float scale_h = std::sqrt(sig[q] * mn) / vn_n;
                    for (int i = 0; i < m; ++i) wq[i] = (uq[i] < 0.0f) ? (-uq[i] * scale_w) : fill_val;
                    for (int j = 0; j < k; ++j) hq[j] = (vq[j] < 0.0f) ? (-vq[j] * scale_h) : fill_val;
                } else {
                    for (int i = 0; i < m; ++i) wq[i] = fill_val;
                    for (int j = 0; j < k; ++j) hq[j] = fill_val;
                }
            }
            svd_ok = true;
        }
    }

    // Fill any remaining components (or all if m < k / svd failed)
    uint32_t rng = 123456789u;
    float rscale = std::sqrt(avg_x / (float)r);
    int start_q = svd_ok ? svd_r : 0;
    for (int q = start_q; q < r; ++q) {
        float* wq = &W[(size_t)q * m];
        float* hq = &H[(size_t)q * k];
        for (int i = 0; i < m; ++i) wq[i] = rscale * ((float)(xorshift32(rng) >> 8) * (1.0f / 16777216.0f) + 0.01f);
        for (int j = 0; j < k; ++j) hq[j] = rscale * ((float)(xorshift32(rng) >> 8) * (1.0f / 16777216.0f) + 0.01f);
    }

    // 2. Accelerated HALS with 4-way unrolled inner updates!
    std::vector<float> WtX((size_t)r * k);
    std::vector<float> WtW((size_t)r * r);
    std::vector<float> XHt((size_t)r * m);
    std::vector<float> HHt((size_t)r * r);
    std::vector<float> tmp_h(k);
    std::vector<float> tmp_w(m);

    constexpr int MAX_OUTER = 48;
    constexpr int INNER_H = 3;
    constexpr int INNER_W = 3;
    double prev_err = x_norm2;

    for (int outer = 0; outer < MAX_OUTER; ++outer) {
        // --- Update H ---
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, r, k, m,
                    1.0f, W.data(), m, X.data(), k, 0.0f, WtX.data(), k);
        cblas_ssyrk(CblasRowMajor, CblasUpper, CblasNoTrans, r, m, 1.0f, W.data(), m, 0.0f, WtW.data(), r);
        for (int p = 0; p < r; ++p)
            for (int q = p + 1; q < r; ++q)
                WtW[(size_t)q * r + p] = WtW[(size_t)p * r + q];

        for (int in = 0; in < INNER_H; ++in) {
            for (int q = 0; q < r; ++q) {
                float denom = WtW[(size_t)q * r + q];
                if (denom < 1e-12f) continue;
                float inv_d = 1.0f / denom;
                float* __restrict__ th = tmp_h.data();
                std::memcpy(th, &WtX[(size_t)q * k], k * sizeof(float));
                const float* wtw_q = &WtW[(size_t)q * r];
                int p = 0;
                for (; p + 3 < r; p += 4) {
                    float g0 = (p == q) ? 0.0f : wtw_q[p];
                    float g1 = (p + 1 == q) ? 0.0f : wtw_q[p + 1];
                    float g2 = (p + 2 == q) ? 0.0f : wtw_q[p + 2];
                    float g3 = (p + 3 == q) ? 0.0f : wtw_q[p + 3];
                    const float* __restrict__ h0 = &H[(size_t)p * k];
                    const float* __restrict__ h1 = &H[(size_t)(p + 1) * k];
                    const float* __restrict__ h2 = &H[(size_t)(p + 2) * k];
                    const float* __restrict__ h3 = &H[(size_t)(p + 3) * k];
                    #pragma GCC ivdep
                    for (int j = 0; j < k; ++j)
                        th[j] -= g0 * h0[j] + g1 * h1[j] + g2 * h2[j] + g3 * h3[j];
                }
                for (; p < r; ++p) {
                    if (p == q) continue;
                    float g = wtw_q[p];
                    const float* __restrict__ hp = &H[(size_t)p * k];
                    #pragma GCC ivdep
                    for (int j = 0; j < k; ++j) th[j] -= g * hp[j];
                }
                float* __restrict__ hq = &H[(size_t)q * k];
                #pragma GCC ivdep
                for (int j = 0; j < k; ++j) {
                    float v = th[j] * inv_d;
                    hq[j] = (v > 0.0f) ? v : 0.0f;
                }
            }
        }

        // --- Update W ---
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, r, m, k,
                    1.0f, H.data(), k, X.data(), k, 0.0f, XHt.data(), m);
        cblas_ssyrk(CblasRowMajor, CblasUpper, CblasNoTrans, r, k, 1.0f, H.data(), k, 0.0f, HHt.data(), r);
        for (int p = 0; p < r; ++p)
            for (int q = p + 1; q < r; ++q)
                HHt[(size_t)q * r + p] = HHt[(size_t)p * r + q];

        for (int in = 0; in < INNER_W; ++in) {
            for (int q = 0; q < r; ++q) {
                float denom = HHt[(size_t)q * r + q];
                if (denom < 1e-12f) continue;
                float inv_d = 1.0f / denom;
                float* __restrict__ tw = tmp_w.data();
                std::memcpy(tw, &XHt[(size_t)q * m], m * sizeof(float));
                const float* hht_q = &HHt[(size_t)q * r];
                int p = 0;
                for (; p + 3 < r; p += 4) {
                    float g0 = (p == q) ? 0.0f : hht_q[p];
                    float g1 = (p + 1 == q) ? 0.0f : hht_q[p + 1];
                    float g2 = (p + 2 == q) ? 0.0f : hht_q[p + 2];
                    float g3 = (p + 3 == q) ? 0.0f : hht_q[p + 3];
                    const float* __restrict__ w0 = &W[(size_t)p * m];
                    const float* __restrict__ w1 = &W[(size_t)(p + 1) * m];
                    const float* __restrict__ w2 = &W[(size_t)(p + 2) * m];
                    const float* __restrict__ w3 = &W[(size_t)(p + 3) * m];
                    #pragma GCC ivdep
                    for (int i = 0; i < m; ++i)
                        tw[i] -= g0 * w0[i] + g1 * w1[i] + g2 * w2[i] + g3 * w3[i];
                }
                for (; p < r; ++p) {
                    if (p == q) continue;
                    float g = hht_q[p];
                    const float* __restrict__ wp = &W[(size_t)p * m];
                    #pragma GCC ivdep
                    for (int i = 0; i < m; ++i) tw[i] -= g * wp[i];
                }
                float* __restrict__ wq = &W[(size_t)q * m];
                #pragma GCC ivdep
                for (int i = 0; i < m; ++i) {
                    float v = tw[i] * inv_d;
                    wq[i] = (v > 0.0f) ? v : 0.0f;
                }
            }
        }

        // Check reconstruction error every 5 outer iterations
        if (outer >= 10 && (outer % 5 == 0)) {
            cblas_ssyrk(CblasRowMajor, CblasUpper, CblasNoTrans, r, m, 1.0f, W.data(), m, 0.0f, WtW.data(), r);
            double cross = 0.0, quad = 0.0;
            for (int q = 0; q < r; ++q) {
                const float* xhq = &XHt[(size_t)q * m];
                const float* wq = &W[(size_t)q * m];
                for (int i = 0; i < m; ++i) cross += (double)xhq[i] * (double)wq[i];
                quad += (double)WtW[(size_t)q * r + q] * (double)HHt[(size_t)q * r + q];
                for (int p = q + 1; p < r; ++p) {
                    quad += 2.0 * (double)WtW[(size_t)q * r + p] * (double)HHt[(size_t)q * r + p];
                }
            }
            double err = std::max(0.0, x_norm2 - 2.0 * cross + quad);
            if (prev_err - err <= 4e-4 * prev_err) break;
            prev_err = err;
        }
    }

    // Build Python lists W (m x r) and H (r x k)
    PyObject* W_list = PyList_New(m);
    for (int i = 0; i < m; ++i) {
        PyObject* row = PyList_New(r);
        for (int q = 0; q < r; ++q) {
            PyList_SET_ITEM(row, q, PyFloat_FromDouble((double)W[(size_t)q * m + i]));
        }
        PyList_SET_ITEM(W_list, i, row);
    }
    PyObject* H_list = PyList_New(r);
    for (int q = 0; q < r; ++q) {
        PyObject* row = PyList_New(k);
        const float* hq = &H[(size_t)q * k];
        for (int j = 0; j < k; ++j) {
            PyList_SET_ITEM(row, j, PyFloat_FromDouble((double)hq[j]));
        }
        PyList_SET_ITEM(H_list, q, row);
    }
    return Py_BuildValue("(NN)", W_list, H_list);
}

static PyMethodDef Methods[] = {
    {"nmf_fast", nmf_fast, METH_VARARGS, "Fast Gram-SVD NNDSVDa + Accelerated HALS NMF"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_nmf_ext", nullptr, -1, Methods
};

PyMODINIT_FUNC PyInit__nmf_ext(void) {
    return PyModule_Create(&moduledef);
}
