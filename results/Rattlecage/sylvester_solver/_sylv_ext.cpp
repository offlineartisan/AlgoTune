#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <complex>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cblas.h>
#include <immintrin.h>

using c64 = std::complex<float>;
using c128 = std::complex<double>;

extern "C" {
void cgehrd_(const int* n, const int* ilo, const int* ihi, void* a, const int* lda,
             void* tau, void* work, const int* lwork, int* info);
void cunmhr_(const char* side, const char* trans, const int* m, const int* n,
             const int* ilo, const int* ihi, const void* a, const int* lda,
             const void* tau, void* c, const int* ldc, void* work, const int* lwork, int* info);
}

using cgehrd_fn = void (*)(int*, int*, int*, void*, int*, void*, void*, int*, int*);
using cunmhr_fn = void (*)(char*, char*, int*, int*, int*, int*, void*, int*, void*, void*, int*, void*, int*, int*);
static cgehrd_fn g_scipy_cgehrd = nullptr;
static cunmhr_fn g_scipy_cunmhr = nullptr;

static void init_scipy_lapack() {
    if (g_scipy_cgehrd && g_scipy_cunmhr) return;
    PyObject* mod = PyImport_ImportModule("scipy.linalg.cython_lapack");
    if (!mod) { PyErr_Clear(); return; }
    PyObject* capi = PyObject_GetAttrString(mod, "__pyx_capi__");
    Py_DECREF(mod);
    if (!capi) { PyErr_Clear(); return; }
    auto get_ptr = [&](const char* name) -> void* {
        PyObject* cap = PyDict_GetItemString(capi, name);
        if (cap && PyCapsule_CheckExact(cap))
            return PyCapsule_GetPointer(cap, PyCapsule_GetName(cap));
        return nullptr;
    };
    g_scipy_cgehrd = (cgehrd_fn)get_ptr("cgehrd");
    g_scipy_cunmhr = (cunmhr_fn)get_ptr("cunmhr");
    Py_DECREF(capi);
}

static inline void call_cgehrd(int n, int ilo, int ihi, c64* a, int lda, c64* tau, c64* work, int lwork, int* info) {
    if (g_scipy_cgehrd) g_scipy_cgehrd(&n, &ilo, &ihi, a, &lda, tau, work, &lwork, info);
    else cgehrd_(&n, &ilo, &ihi, a, &lda, tau, work, &lwork, info);
}

static inline void call_cunmhr(char side, char trans, int m, int n, int ilo, int ihi,
                               const c64* a, int lda, const c64* tau, c64* c, int ldc,
                               c64* work, int lwork, int* info) {
    if (g_scipy_cunmhr) g_scipy_cunmhr(&side, &trans, &m, &n, &ilo, &ihi, (void*)a, &lda, (void*)tau, c, &ldc, work, &lwork, info);
    else cunmhr_(&side, &trans, &m, &n, &ilo, &ihi, a, &lda, tau, c, &ldc, work, &lwork, info);
}

// Persistent reusable workspace (zero malloc/page-fault overhead across calls!)
struct SylvWork {
    std::vector<c64> A32, B32, tauA, tauB, work, U_col, V_col;
    std::vector<double> Ar, Ai, As, Br, Bi, Bs, Xr, Xi, Xs, P1, P2, P3;
    std::vector<c128> Q_col, X_col, R_col;
    std::vector<float> Hr, Hi, Vr, Vi;
    std::vector<float> Tr, Ti, Ts, Sr, Si, Ss;
    std::vector<float> U_r, U_i, U_s, U_d, V_r, V_i, V_s, V_d;
    std::vector<float> Cr, Ci, Cs, Dr, Di, Ds, Q1, Q2, Q3;
    // QR window scratch
    std::vector<float> Ur, Ui, Wr, Wi, T1, T2, T3, S1, S2;
    std::vector<int> v_lo, v_hi;

    void ensure(int m, int n, int max_w) {
        size_t mm = (size_t)m * m, nn = (size_t)n * n, mn = (size_t)m * n;
        size_t mx = std::max(mm, nn);
        int max_mn = std::max(m, n);
        auto grow = [](auto& v, size_t sz) { if (v.size() < sz) v.resize(sz); };
        grow(A32, mm); grow(B32, nn); grow(tauA, m); grow(tauB, n);
        grow(work, (size_t)max_mn * 64);
        grow(U_col, mm); grow(V_col, nn);
        grow(Ar, mm); grow(Ai, mm); grow(As, mm);
        grow(Br, nn); grow(Bi, nn); grow(Bs, nn);
        grow(Xr, mn); grow(Xi, mn); grow(Xs, mn);
        grow(P1, mn); grow(P2, mn); grow(P3, mn);
        grow(Q_col, mn); grow(X_col, mn); grow(R_col, mn);
        grow(Hr, mx); grow(Hi, mx); grow(Vr, mx); grow(Vi, mx);
        grow(Tr, mm); grow(Ti, mm); grow(Ts, mm);
        grow(Sr, nn); grow(Si, nn); grow(Ss, nn);
        grow(U_r, mm); grow(U_i, mm); grow(U_s, mm); grow(U_d, mm);
        grow(V_r, nn); grow(V_i, nn); grow(V_s, nn); grow(V_d, nn);
        grow(Cr, mn); grow(Ci, mn); grow(Cs, mn);
        grow(Dr, mn); grow(Di, mn); grow(Ds, mn);
        grow(Q1, mn); grow(Q2, mn); grow(Q3, mn);
        grow(Ur, (size_t)max_w * max_w); grow(Ui, (size_t)max_w * max_w);
        grow(Wr, (size_t)max_w * max_w); grow(Wi, (size_t)max_w * max_w);
        grow(T1, (size_t)max_mn * max_w); grow(T2, (size_t)max_mn * max_w); grow(T3, (size_t)max_mn * max_w);
        grow(S1, (size_t)max_mn * max_w); grow(S2, (size_t)max_mn * max_w);
        grow(v_lo, max_mn); grow(v_hi, max_mn);
    }
};
static SylvWork g_w;

static void apply_right_3m(int rows, int k, float* __restrict__ Xr, float* __restrict__ Xi, int ldX,
                           const float* __restrict__ Ur_col, const float* __restrict__ Ui_col, int ldU,
                           float* __restrict__ T1, float* __restrict__ T2, float* __restrict__ T3,
                           float* __restrict__ S1, float* __restrict__ S2) {
    if (rows <= 0 || k <= 0) return;
    for (int i = 0; i < rows; ++i) {
        const float* xr = Xr + (size_t)i * ldX;
        const float* xi = Xi + (size_t)i * ldX;
        float* s = S1 + (size_t)i * k;
        #pragma GCC ivdep
        for (int j = 0; j < k; ++j) s[j] = xr[j] + xi[j];
    }
    for (int j = 0; j < k; ++j) {
        const float* ur = Ur_col + (size_t)j * ldU;
        const float* ui = Ui_col + (size_t)j * ldU;
        float* s = S2 + (size_t)j * k;
        #pragma GCC ivdep
        for (int i = 0; i < k; ++i) s[i] = ur[i] + ui[i];
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, k, k, 1.0f, Xr, ldX, Ur_col, ldU, 0.0f, T1, k);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, k, k, 1.0f, Xi, ldX, Ui_col, ldU, 0.0f, T2, k);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, k, k, 1.0f, S1, k,   S2,     k,   0.0f, T3, k);
    for (int i = 0; i < rows; ++i) {
        float* xr = Xr + (size_t)i * ldX;
        float* xi = Xi + (size_t)i * ldX;
        const float* t1 = T1 + (size_t)i * k;
        const float* t2 = T2 + (size_t)i * k;
        const float* t3 = T3 + (size_t)i * k;
        #pragma GCC ivdep
        for (int j = 0; j < k; ++j) {
            xr[j] = t1[j] - t2[j];
            xi[j] = t3[j] - t1[j] - t2[j];
        }
    }
}

static void apply_left_conj_3m(int k, int cols,
                               const float* __restrict__ Ur_col, const float* __restrict__ Ui_col, int ldU,
                               float* __restrict__ Xr, float* __restrict__ Xi, int ldX,
                               float* __restrict__ T1, float* __restrict__ T2, float* __restrict__ T3,
                               float* __restrict__ S1, float* __restrict__ S2) {
    if (k <= 0 || cols <= 0) return;
    for (int i = 0; i < k; ++i) {
        const float* ur = Ur_col + (size_t)i * ldU;
        const float* ui = Ui_col + (size_t)i * ldU;
        float* s = S1 + (size_t)i * k;
        #pragma GCC ivdep
        for (int j = 0; j < k; ++j) s[j] = ur[j] - ui[j];
    }
    for (int i = 0; i < k; ++i) {
        const float* xr = Xr + (size_t)i * ldX;
        const float* xi = Xi + (size_t)i * ldX;
        float* s = S2 + (size_t)i * cols;
        #pragma GCC ivdep
        for (int j = 0; j < cols; ++j) s[j] = xr[j] + xi[j];
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, k, cols, k,  1.0f, Ur_col, ldU, Xr, ldX, 0.0f, T1, cols);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, k, cols, k, -1.0f, Ui_col, ldU, Xi, ldX, 0.0f, T2, cols);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, k, cols, k,  1.0f, S1,     k,   S2, cols, 0.0f, T3, cols);
    for (int i = 0; i < k; ++i) {
        float* xr = Xr + (size_t)i * ldX;
        float* xi = Xi + (size_t)i * ldX;
        const float* t1 = T1 + (size_t)i * cols;
        const float* t2 = T2 + (size_t)i * cols;
        const float* t3 = T3 + (size_t)i * cols;
        #pragma GCC ivdep
        for (int j = 0; j < cols; ++j) {
            xr[j] = t1[j] - t2[j];
            xi[j] = t3[j] - t1[j] - t2[j];
        }
    }
}

static inline void compute_givens_f32(float xr, float xi, float yr, float yi,
                                      float& cs, float& sr, float& si, bool& trivial) {
    float x2 = xr * xr + xi * xi;
    float y2 = yr * yr + yi * yi;
    float r2 = x2 + y2;
    if (r2 == 0.0f || y2 == 0.0f) {
        cs = 1.0f; sr = 0.0f; si = 0.0f; trivial = true;
        return;
    }
    trivial = false;
    float r = std::sqrt(r2);
    if (x2 == 0.0f) {
        cs = 0.0f; float inv = 1.0f / r; sr = yr * inv; si = -yi * inv;
    } else {
        float ax = std::sqrt(x2);
        cs = ax / r;
        float inv = 1.0f / (ax * r);
        sr = (xr * yr + xi * yi) * inv;
        si = (xi * yr - xr * yi) * inv;
    }
}

static bool small_qr_f32(int n, float* __restrict__ Hr, float* __restrict__ Hi,
                         float* __restrict__ Qr, float* __restrict__ Qi, bool want_q, float EPS) {
    if (want_q) {
        std::memset(Qr, 0, (size_t)n * n * sizeof(float));
        std::memset(Qi, 0, (size_t)n * n * sizeof(float));
        for (int i = 0; i < n; ++i) Qr[i * n + i] = 1.0f;
    }
    int m = n - 1, iter = 0, its = 0, max_iter = 60 * n;
    while (m > 0) {
        if (++iter > max_iter) return false;
        int l = m;
        while (l > 0) {
            float sub = std::fabs(Hr[l * n + l - 1]) + std::fabs(Hi[l * n + l - 1]);
            float d0 = std::fabs(Hr[(l - 1) * n + l - 1]) + std::fabs(Hi[(l - 1) * n + l - 1]);
            float d1 = std::fabs(Hr[l * n + l]) + std::fabs(Hi[l * n + l]);
            if (sub <= EPS * (d0 + d1)) {
                Hr[l * n + l - 1] = 0.0f; Hi[l * n + l - 1] = 0.0f;
                break;
            }
            --l;
        }
        if (l == m) { --m; its = 0; continue; }
        ++its;
        c64 a(Hr[(m - 1) * n + m - 1], Hi[(m - 1) * n + m - 1]);
        c64 b(Hr[(m - 1) * n + m], Hi[(m - 1) * n + m]);
        c64 c(Hr[m * n + m - 1], Hi[m * n + m - 1]);
        c64 d(Hr[m * n + m], Hi[m * n + m]);
        c64 shift;
        if (its == 10 || its == 20 || (its > 20 && its % 10 == 0)) {
            float s = std::abs(c) + (m >= 2 ? std::abs(c64(Hr[(m - 1) * n + m - 2], Hi[(m - 1) * n + m - 2])) : 0.0f);
            shift = d + c64(0.75f * s, 0.4375f * s);
        } else {
            c64 ht = 0.5f * (a + d), df = 0.5f * (a - d);
            c64 disc = std::sqrt(df * df + b * c);
            c64 e1 = ht + disc, e2 = ht - disc;
            shift = (std::norm(e1 - d) <= std::norm(e2 - d)) ? e1 : e2;
        }
        float xr = Hr[l * n + l] - shift.real(), xi = Hi[l * n + l] - shift.imag();
        float yr = Hr[(l + 1) * n + l], yi = Hi[(l + 1) * n + l];
        for (int k = l; k < m; ++k) {
            if (k > l) {
                xr = Hr[k * n + k - 1]; xi = Hi[k * n + k - 1];
                yr = Hr[(k + 1) * n + k - 1]; yi = Hi[(k + 1) * n + k - 1];
            }
            float cs, sr, si; bool triv;
            compute_givens_f32(xr, xi, yr, yi, cs, sr, si, triv);
            if (triv) continue;
            int js = (k > l) ? (k - 1) : l;
            #pragma GCC ivdep
            for (int j = js; j < n; ++j) {
                float a0r = Hr[k * n + j], a0i = Hi[k * n + j];
                float a1r = Hr[(k + 1) * n + j], a1i = Hi[(k + 1) * n + j];
                Hr[k * n + j]       = cs * a0r + sr * a1r - si * a1i;
                Hi[k * n + j]       = cs * a0i + sr * a1i + si * a1r;
                Hr[(k + 1) * n + j] = cs * a1r - sr * a0r - si * a0i;
                Hi[(k + 1) * n + j] = cs * a1i - sr * a0i + si * a0r;
            }
            if (k > l) { Hr[(k + 1) * n + k - 1] = 0.0f; Hi[(k + 1) * n + k - 1] = 0.0f; }
            int ie = std::min(k + 2, m);
            for (int i = 0; i <= ie; ++i) {
                float a0r = Hr[i * n + k], a0i = Hi[i * n + k];
                float a1r = Hr[i * n + k + 1], a1i = Hi[i * n + k + 1];
                Hr[i * n + k]     = cs * a0r + sr * a1r + si * a1i;
                Hi[i * n + k]     = cs * a0i + sr * a1i - si * a1r;
                Hr[i * n + k + 1] = cs * a1r - sr * a0r + si * a0i;
                Hi[i * n + k + 1] = cs * a1i - sr * a0i - si * a0r;
            }
            if (want_q) {
                float* q0r = Qr + k * n; float* q0i = Qi + k * n;
                float* q1r = Qr + (k + 1) * n; float* q1i = Qi + (k + 1) * n;
                #pragma GCC ivdep
                for (int i = 0; i < n; ++i) {
                    float a0r = q0r[i], a0i = q0i[i], a1r = q1r[i], a1i = q1i[i];
                    q0r[i] = cs * a0r + sr * a1r + si * a1i;
                    q0i[i] = cs * a0i + sr * a1i - si * a1r;
                    q1r[i] = cs * a1r - sr * a0r + si * a0i;
                    q1i[i] = cs * a1i - sr * a0i - si * a0r;
                }
            }
        }
    }
    return true;
}

static bool multishift_qr_aed_3m(int n, float* __restrict__ Hr, float* __restrict__ Hi,
                                 float* __restrict__ Vr, float* __restrict__ Vi) {
    constexpr float EPS = 4.0e-6f;
    constexpr int NS_MAX = 28;
    constexpr int WIN_SZ = 96;
    constexpr int MAX_W = 112;

    std::memset(Vr, 0, (size_t)n * n * sizeof(float));
    std::memset(Vi, 0, (size_t)n * n * sizeof(float));
    int* v_lo = g_w.v_lo.data();
    int* v_hi = g_w.v_hi.data();
    for (int i = 0; i < n; ++i) { Vr[(size_t)i * n + i] = 1.0f; v_lo[i] = v_hi[i] = i; }

    float* Ur = g_w.Ur.data(); float* Ui = g_w.Ui.data();
    float* Wr = g_w.Wr.data(); float* Wi = g_w.Wi.data();
    float* T1 = g_w.T1.data(); float* T2 = g_w.T2.data(); float* T3 = g_w.T3.data();
    float* S1 = g_w.S1.data(); float* S2 = g_w.S2.data();

    auto apply_V = [&](int w0, int ws) {
        int lo = n, hi = -1;
        for (int j = w0; j < w0 + ws; ++j) {
            if (v_lo[j] < lo) lo = v_lo[j];
            if (v_hi[j] > hi) hi = v_hi[j];
        }
        for (int j = w0; j < w0 + ws; ++j) { v_lo[j] = lo; v_hi[j] = hi; }
        apply_right_3m(hi - lo + 1, ws, Vr + (size_t)lo * n + w0, Vi + (size_t)lo * n + w0, n,
                       Ur, Ui, ws, T1, T2, T3, S1, S2);
    };

    int m = n - 1, sweeps = 0, its = 0, max_sweeps = 20 * n;
    c64 shifts[MAX_W], sp[MAX_W];
    int pos[MAX_W], u_lo[MAX_W], u_hi[MAX_W];

    while (m > 0) {
        if (++sweeps > max_sweeps) return false;
        int l = m;
        while (l > 0) {
            float sub = std::fabs(Hr[(size_t)l * n + l - 1]) + std::fabs(Hi[(size_t)l * n + l - 1]);
            float d0 = std::fabs(Hr[(size_t)(l - 1) * n + l - 1]) + std::fabs(Hi[(size_t)(l - 1) * n + l - 1]);
            float d1 = std::fabs(Hr[(size_t)l * n + l]) + std::fabs(Hi[(size_t)l * n + l]);
            if (sub <= EPS * (d0 + d1)) {
                Hr[(size_t)l * n + l - 1] = 0.0f; Hi[(size_t)l * n + l - 1] = 0.0f;
                break;
            }
            --l;
        }
        if (l == m) { --m; its = 0; continue; }
        int len = m - l + 1;

        if (len <= 24) {
            for (int i = 0; i < len; ++i) {
                std::memcpy(Wr + i * len, Hr + (size_t)(l + i) * n + l, len * sizeof(float));
                std::memcpy(Wi + i * len, Hi + (size_t)(l + i) * n + l, len * sizeof(float));
            }
            if (!small_qr_f32(len, Wr, Wi, Ur, Ui, true, EPS)) return false;
            for (int i = 0; i < len; ++i) {
                std::memcpy(Hr + (size_t)(l + i) * n + l, Wr + i * len, len * sizeof(float));
                std::memcpy(Hi + (size_t)(l + i) * n + l, Wi + i * len, len * sizeof(float));
            }
            apply_right_3m(l, len, Hr + l, Hi + l, n, Ur, Ui, len, T1, T2, T3, S1, S2);
            apply_left_conj_3m(len, n - m - 1, Ur, Ui, len, Hr + (size_t)l * n + m + 1, Hi + (size_t)l * n + m + 1, n, T1, T2, T3, S1, S2);
            apply_V(l, len);
            m = l - 1; its = 0;
            continue;
        }

        int nw = std::min(NS_MAX + 6, len - 1);
        int kw = m - nw + 1;
        c64 s_sub(Hr[(size_t)kw * n + kw - 1], Hi[(size_t)kw * n + kw - 1]);
        for (int i = 0; i < nw; ++i) {
            std::memcpy(Wr + i * nw, Hr + (size_t)(kw + i) * n + kw, nw * sizeof(float));
            std::memcpy(Wi + i * nw, Hi + (size_t)(kw + i) * n + kw, nw * sizeof(float));
        }
        if (!small_qr_f32(nw, Wr, Wi, Ur, Ui, true, EPS)) return false;
        for (int j = 0; j < nw; ++j) sp[j] = s_sub * std::conj(c64(Ur[j * nw], Ui[j * nw]));

        auto swap_tri = [&](int p) {
            float cs, sr, si; bool triv;
            compute_givens_f32(Wr[p * nw + p + 1], Wi[p * nw + p + 1],
                               Wr[(p + 1) * nw + p + 1] - Wr[p * nw + p],
                               Wi[(p + 1) * nw + p + 1] - Wi[p * nw + p], cs, sr, si, triv);
            if (triv) return;
            for (int j = p; j < nw; ++j) {
                float a0r = Wr[p * nw + j], a0i = Wi[p * nw + j], a1r = Wr[(p + 1) * nw + j], a1i = Wi[(p + 1) * nw + j];
                Wr[p * nw + j] = cs * a0r + sr * a1r - si * a1i; Wi[p * nw + j] = cs * a0i + sr * a1i + si * a1r;
                Wr[(p + 1) * nw + j] = cs * a1r - sr * a0r - si * a0i; Wi[(p + 1) * nw + j] = cs * a1i - sr * a0i + si * a0r;
            }
            for (int i = 0; i <= p + 1; ++i) {
                float a0r = Wr[i * nw + p], a0i = Wi[i * nw + p], a1r = Wr[i * nw + p + 1], a1i = Wi[i * nw + p + 1];
                Wr[i * nw + p] = cs * a0r + sr * a1r + si * a1i; Wi[i * nw + p] = cs * a0i + sr * a1i - si * a1r;
                Wr[i * nw + p + 1] = cs * a1r - sr * a0r + si * a0i; Wi[i * nw + p + 1] = cs * a1i - sr * a0i - si * a0r;
            }
            Wr[(p + 1) * nw + p] = 0.0f; Wi[(p + 1) * nw + p] = 0.0f;
            float* u0r = Ur + p * nw; float* u0i = Ui + p * nw;
            float* u1r = Ur + (p + 1) * nw; float* u1i = Ui + (p + 1) * nw;
            #pragma GCC ivdep
            for (int i = 0; i < nw; ++i) {
                float a0r = u0r[i], a0i = u0i[i], a1r = u1r[i], a1i = u1i[i];
                u0r[i] = cs * a0r + sr * a1r + si * a1i; u0i[i] = cs * a0i + sr * a1i - si * a1r;
                u1r[i] = cs * a1r - sr * a0r + si * a0i; u1i[i] = cs * a1i - sr * a0i - si * a0r;
            }
            sp[p] = s_sub * std::conj(c64(u0r[0], u0i[0]));
            sp[p + 1] = s_sub * std::conj(c64(u1r[0], u1i[0]));
        };

        float h_prev_diag = std::fabs(Hr[(size_t)(kw - 1) * n + kw - 1]) + std::fabs(Hi[(size_t)(kw - 1) * n + kw - 1]);
        int k_cur = nw - 1, nd = 0, n_tested = 0;
        while (k_cur >= 0 && n_tested < nw) {
            ++n_tested;
            float diag_mag = std::fabs(Wr[k_cur * nw + k_cur]) + std::fabs(Wi[k_cur * nw + k_cur]);
            float sp_mag = std::fabs(sp[k_cur].real()) + std::fabs(sp[k_cur].imag());
            if (sp_mag <= EPS * std::max(diag_mag, h_prev_diag)) {
                ++nd; --k_cur;
            } else {
                int ifst = n_tested - 1 - nd;
                for (int p = k_cur - 1; p >= ifst; --p) swap_tri(p);
            }
        }

        int nu = nw - nd;
        for (int i = 0; i < nu; ++i) shifts[i] = c64(Wr[i * nw + i], Wi[i * nw + i]);

        if (nd > 0) {
            for (int k = nu - 2; k >= 0; --k) {
                float cs, sr, si; bool triv;
                compute_givens_f32(sp[k].real(), sp[k].imag(), sp[k + 1].real(), sp[k + 1].imag(), cs, sr, si, triv);
                if (triv) continue;
                c64 s0 = sp[k], s1 = sp[k + 1];
                sp[k] = c64(cs * s0.real() + sr * s1.real() - si * s1.imag(), cs * s0.imag() + sr * s1.imag() + si * s1.real());
                sp[k + 1] = c64(0.0f, 0.0f);
                for (int j = 0; j < nw; ++j) {
                    float a0r = Wr[k * nw + j], a0i = Wi[k * nw + j], a1r = Wr[(k + 1) * nw + j], a1i = Wi[(k + 1) * nw + j];
                    Wr[k * nw + j] = cs * a0r + sr * a1r - si * a1i; Wi[k * nw + j] = cs * a0i + sr * a1i + si * a1r;
                    Wr[(k + 1) * nw + j] = cs * a1r - sr * a0r - si * a0i; Wi[(k + 1) * nw + j] = cs * a1i - sr * a0i + si * a0r;
                }
                for (int i = 0; i < nu; ++i) {
                    float a0r = Wr[i * nw + k], a0i = Wi[i * nw + k], a1r = Wr[i * nw + k + 1], a1i = Wi[i * nw + k + 1];
                    Wr[i * nw + k] = cs * a0r + sr * a1r + si * a1i; Wi[i * nw + k] = cs * a0i + sr * a1i - si * a1r;
                    Wr[i * nw + k + 1] = cs * a1r - sr * a0r + si * a0i; Wi[i * nw + k + 1] = cs * a1i - sr * a0i - si * a0r;
                }
                float* u0r = Ur + k * nw; float* u0i = Ui + k * nw;
                float* u1r = Ur + (k + 1) * nw; float* u1i = Ui + (k + 1) * nw;
                #pragma GCC ivdep
                for (int i = 0; i < nw; ++i) {
                    float a0r = u0r[i], a0i = u0i[i], a1r = u1r[i], a1i = u1i[i];
                    u0r[i] = cs * a0r + sr * a1r + si * a1i; u0i[i] = cs * a0i + sr * a1i - si * a1r;
                    u1r[i] = cs * a1r - sr * a0r + si * a0i; u1i[i] = cs * a1i - sr * a0i - si * a0r;
                }
            }
            for (int col = 0; col < nu - 2; ++col) {
                for (int row = nu - 2; row >= col + 1; --row) {
                    float cs, sr, si; bool triv;
                    compute_givens_f32(Wr[row * nw + col], Wi[row * nw + col], Wr[(row + 1) * nw + col], Wi[(row + 1) * nw + col], cs, sr, si, triv);
                    if (triv) continue;
                    for (int j = col; j < nw; ++j) {
                        float a0r = Wr[row * nw + j], a0i = Wi[row * nw + j], a1r = Wr[(row + 1) * nw + j], a1i = Wi[(row + 1) * nw + j];
                        Wr[row * nw + j] = cs * a0r + sr * a1r - si * a1i; Wi[row * nw + j] = cs * a0i + sr * a1i + si * a1r;
                        Wr[(row + 1) * nw + j] = cs * a1r - sr * a0r - si * a0i; Wi[(row + 1) * nw + j] = cs * a1i - sr * a0i + si * a0r;
                    }
                    Wr[(row + 1) * nw + col] = 0.0f; Wi[(row + 1) * nw + col] = 0.0f;
                    for (int i = 0; i < nu; ++i) {
                        float a0r = Wr[i * nw + row], a0i = Wi[i * nw + row], a1r = Wr[i * nw + row + 1], a1i = Wi[i * nw + row + 1];
                        Wr[i * nw + row] = cs * a0r + sr * a1r + si * a1i; Wi[i * nw + row] = cs * a0i + sr * a1i - si * a1r;
                        Wr[i * nw + row + 1] = cs * a1r - sr * a0r + si * a0i; Wi[i * nw + row + 1] = cs * a1i - sr * a0i - si * a0r;
                    }
                    float* u0r = Ur + row * nw; float* u0i = Ui + row * nw;
                    float* u1r = Ur + (row + 1) * nw; float* u1i = Ui + (row + 1) * nw;
                    #pragma GCC ivdep
                    for (int i = 0; i < nw; ++i) {
                        float a0r = u0r[i], a0i = u0i[i], a1r = u1r[i], a1i = u1i[i];
                        u0r[i] = cs * a0r + sr * a1r + si * a1i; u0i[i] = cs * a0i + sr * a1i - si * a1r;
                        u1r[i] = cs * a1r - sr * a0r + si * a0i; u1i[i] = cs * a1i - sr * a0i - si * a0r;
                    }
                }
            }
            for (int i = 0; i < nw; ++i) {
                std::memcpy(Hr + (size_t)(kw + i) * n + kw, Wr + i * nw, nw * sizeof(float));
                std::memcpy(Hi + (size_t)(kw + i) * n + kw, Wi + i * nw, nw * sizeof(float));
            }
            Hr[(size_t)kw * n + kw - 1] = (nu > 0) ? sp[0].real() : 0.0f;
            Hi[(size_t)kw * n + kw - 1] = (nu > 0) ? sp[0].imag() : 0.0f;
            for (int i = 1; i < nw; ++i) { Hr[(size_t)(kw + i) * n + kw - 1] = 0.0f; Hi[(size_t)(kw + i) * n + kw - 1] = 0.0f; }

            apply_right_3m(kw, nw, Hr + kw, Hi + kw, n, Ur, Ui, nw, T1, T2, T3, S1, S2);
            apply_left_conj_3m(nw, n - m - 1, Ur, Ui, nw, Hr + (size_t)kw * n + m + 1, Hi + (size_t)kw * n + m + 1, n, T1, T2, T3, S1, S2);
            apply_V(kw, nw);

            m -= nd; its = 0;
            if (nd >= nw / 4 || m - l + 1 <= 24) continue;
        }

        ++its;
        int ns = std::min(NS_MAX, std::min(nu, std::max(2, (m - l + 1) / 3)));
        if (ns < 2) ns = std::min(2, m - l);
        if (its % 10 == 0) {
            float s = std::fabs(Hr[(size_t)m * n + m - 1]) + std::fabs(Hi[(size_t)m * n + m - 1])
                    + std::fabs(Hr[(size_t)(m - 1) * n + m - 2]) + std::fabs(Hi[(size_t)(m - 1) * n + m - 2]);
            c64 d(Hr[(size_t)m * n + m], Hi[(size_t)m * n + m]);
            for (int b = 0; b < ns; ++b)
                shifts[b] = d + c64((0.75f + 0.13f * b) * s, (0.4375f - 0.09f * b) * s);
        }

        auto apply_win_rot = [&](int ws, int lr, float cs, float sr, float si) {
            float* r0r = Wr + lr * ws; float* r0i = Wi + lr * ws;
            float* r1r = Wr + (lr + 1) * ws; float* r1i = Wi + (lr + 1) * ws;
            #pragma GCC ivdep
            for (int j = std::max(0, lr - 1); j < ws; ++j) {
                float a0r = r0r[j], a0i = r0i[j], a1r = r1r[j], a1i = r1i[j];
                r0r[j] = cs * a0r + sr * a1r - si * a1i; r0i[j] = cs * a0i + sr * a1i + si * a1r;
                r1r[j] = cs * a1r - sr * a0r - si * a0i; r1i[j] = cs * a1i - sr * a0i + si * a0r;
            }
            int ie = std::min(lr + 2, ws - 1), i = 0;
            for (; i + 3 <= ie; i += 4) {
                int p0 = i * ws + lr, p1 = p0 + ws, p2 = p1 + ws, p3 = p2 + ws;
                float a0r = Wr[p0], a0i = Wi[p0], b0r = Wr[p0 + 1], b0i = Wi[p0 + 1];
                float a1r = Wr[p1], a1i = Wi[p1], b1r = Wr[p1 + 1], b1i = Wi[p1 + 1];
                float a2r = Wr[p2], a2i = Wi[p2], b2r = Wr[p2 + 1], b2i = Wi[p2 + 1];
                float a3r = Wr[p3], a3i = Wi[p3], b3r = Wr[p3 + 1], b3i = Wi[p3 + 1];
                Wr[p0] = cs*a0r+sr*b0r+si*b0i; Wi[p0] = cs*a0i+sr*b0i-si*b0r; Wr[p0+1] = cs*b0r-sr*a0r+si*a0i; Wi[p0+1] = cs*b0i-sr*a0i-si*a0r;
                Wr[p1] = cs*a1r+sr*b1r+si*b1i; Wi[p1] = cs*a1i+sr*b1i-si*b1r; Wr[p1+1] = cs*b1r-sr*a1r+si*a1i; Wi[p1+1] = cs*b1i-sr*a1i-si*a1r;
                Wr[p2] = cs*a2r+sr*b2r+si*b2i; Wi[p2] = cs*a2i+sr*b2i-si*b2r; Wr[p2+1] = cs*b2r-sr*a2r+si*a2i; Wi[p2+1] = cs*b2i-sr*a2i-si*a2r;
                Wr[p3] = cs*a3r+sr*b3r+si*b3i; Wi[p3] = cs*a3i+sr*b3i-si*b3r; Wr[p3+1] = cs*b3r-sr*a3r+si*a3i; Wi[p3+1] = cs*b3i-sr*a3i-si*a3r;
            }
            for (; i <= ie; ++i) {
                int p = i * ws + lr;
                float a0r = Wr[p], a0i = Wi[p], a1r = Wr[p + 1], a1i = Wi[p + 1];
                Wr[p] = cs*a0r+sr*a1r+si*a1i; Wi[p] = cs*a0i+sr*a1i-si*a1r;
                Wr[p+1] = cs*a1r-sr*a0r+si*a0i; Wi[p+1] = cs*a1i-sr*a0i-si*a0r;
            }
            int lo = std::min(u_lo[lr], u_lo[lr + 1]);
            int hi = std::max(u_hi[lr], u_hi[lr + 1]);
            u_lo[lr] = u_lo[lr + 1] = lo;
            u_hi[lr] = u_hi[lr + 1] = hi;
            float* u0r = Ur + lr * ws; float* u0i = Ui + lr * ws;
            float* u1r = Ur + (lr + 1) * ws; float* u1i = Ui + (lr + 1) * ws;
            #pragma GCC ivdep
            for (int r = lo; r <= hi; ++r) {
                float a0r = u0r[r], a0i = u0i[r], a1r = u1r[r], a1i = u1i[r];
                u0r[r] = cs * a0r + sr * a1r + si * a1i; u0i[r] = cs * a0i + sr * a1i - si * a1r;
                u1r[r] = cs * a1r - sr * a0r + si * a0i; u1i[r] = cs * a1i - sr * a0i - si * a0r;
            }
        };

        int w_target = std::max(WIN_SZ, 2 * ns + 4);
        int w0 = l;
        int w1 = std::min(m, w0 + w_target - 1);
        int active_first = 0, active_count = 0;

        while (active_first < ns) {
            int ws = w1 - w0 + 1;
            for (int i = 0; i < ws; ++i) {
                std::memcpy(Wr + i * ws, Hr + (size_t)(w0 + i) * n + w0, ws * sizeof(float));
                std::memcpy(Wi + i * ws, Hi + (size_t)(w0 + i) * n + w0, ws * sizeof(float));
            }
            std::memset(Ur, 0, (size_t)ws * ws * sizeof(float));
            std::memset(Ui, 0, (size_t)ws * ws * sizeof(float));
            for (int i = 0; i < ws; ++i) { Ur[i * ws + i] = 1.0f; u_lo[i] = u_hi[i] = i; }

            int max_rot_r = (w1 < m) ? (w1 - 2) : (m - 1);

            if (active_count == 0) {
                for (int b = 0; b < ns; ++b) {
                    float cs, sr, si; bool triv;
                    compute_givens_f32(Wr[0] - shifts[b].real(), Wi[0] - shifts[b].imag(), Wr[ws], Wi[ws], cs, sr, si, triv);
                    if (!triv) apply_win_rot(ws, 0, cs, sr, si);
                    pos[b] = l; active_count = b + 1;
                    int adv_steps = (b < ns - 1) ? 2 : 0;
                    for (int st = 0; st < adv_steps; ++st) {
                        for (int bb = active_first; bb < active_count; ++bb) {
                            int p = pos[bb], r = p + 1;
                            if (r > max_rot_r) continue;
                            int lr = r - w0;
                            compute_givens_f32(Wr[lr * ws + (p - w0)], Wi[lr * ws + (p - w0)],
                                               Wr[(lr + 1) * ws + (p - w0)], Wi[(lr + 1) * ws + (p - w0)], cs, sr, si, triv);
                            if (!triv) apply_win_rot(ws, lr, cs, sr, si);
                            Wr[(lr + 1) * ws + (p - w0)] = 0.0f; Wi[(lr + 1) * ws + (p - w0)] = 0.0f;
                            pos[bb] = p + 1;
                            if (p + 2 == m) active_first = bb + 1;
                        }
                    }
                }
            }
            while (active_first < active_count) {
                if (w1 < m && pos[active_first] + 1 > max_rot_r) break;
                bool progressed = false;
                for (int bb = active_first; bb < active_count; ++bb) {
                    int p = pos[bb], r = p + 1;
                    if (r > max_rot_r) continue;
                    int lr = r - w0;
                    float cs, sr, si; bool triv;
                    compute_givens_f32(Wr[lr * ws + (p - w0)], Wi[lr * ws + (p - w0)],
                                       Wr[(lr + 1) * ws + (p - w0)], Wi[(lr + 1) * ws + (p - w0)], cs, sr, si, triv);
                    if (!triv) apply_win_rot(ws, lr, cs, sr, si);
                    Wr[(lr + 1) * ws + (p - w0)] = 0.0f; Wi[(lr + 1) * ws + (p - w0)] = 0.0f;
                    pos[bb] = p + 1; progressed = true;
                    if (p + 2 == m) active_first = bb + 1;
                }
                if (!progressed) break;
            }
            for (int i = 0; i < ws; ++i) {
                std::memcpy(Hr + (size_t)(w0 + i) * n + w0, Wr + i * ws, ws * sizeof(float));
                std::memcpy(Hi + (size_t)(w0 + i) * n + w0, Wi + i * ws, ws * sizeof(float));
            }
            apply_right_3m(w0, ws, Hr + w0, Hi + w0, n, Ur, Ui, ws, T1, T2, T3, S1, S2);
            apply_left_conj_3m(ws, n - w1 - 1, Ur, Ui, ws, Hr + (size_t)w0 * n + w1 + 1, Hi + (size_t)w0 * n + w1 + 1, n, T1, T2, T3, S1, S2);
            apply_V(w0, ws);

            if (active_first >= ns) break;
            w0 = pos[ns - 1];
            w1 = std::min(m, w0 + w_target - 1);
        }
    }
    return true;
}

// Fast 3M split-real/imag recursive BLAS-3 blocked triangular Sylvester solver:
// T (ColMajor: Tr, Ti, Ts=Tr+Ti, stride ldT), S (ColMajor: Sr, Si, Ss=Sr+Si, stride ldS),
// C (ColMajor: Cr, Ci, stride ldC). Solves T * Y + Y * S = C in-place on Cr, Ci!
static bool blocked_trsyl_3m(const float* Tr, const float* Ti, const float* Ts, int ldT,
                             const float* Sr, const float* Si, const float* Ss, int ldS,
                             float* Cr, float* Ci, int ldC, int m, int n,
                             float* Cs, float* Q1, float* Q2, float* Q3) {
    if (m <= 32 && n <= 32) {
        // Direct AVX-512 column-major back-substitution (zero copies! Cr, Ci already ColMajor!)
        for (int j = 0; j < n; ++j) {
            float* __restrict__ cjr = Cr + (size_t)j * ldC;
            float* __restrict__ cji = Ci + (size_t)j * ldC;
            const float* sjr = Sr + (size_t)j * ldS;
            const float* sji = Si + (size_t)j * ldS;
            for (int k = 0; k < j; ++k) {
                float skr = sjr[k], ski = sji[k];
                const float* __restrict__ ckr = Cr + (size_t)k * ldC;
                const float* __restrict__ cki = Ci + (size_t)k * ldC;
                #pragma GCC ivdep
                for (int i = 0; i < m; ++i) {
                    cjr[i] -= ckr[i] * skr - cki[i] * ski;
                    cji[i] -= ckr[i] * ski + cki[i] * skr;
                }
            }
            float sjjr = sjr[j], sjji = sji[j];
            // Back-substitute i = m-1 .. 0 using column-oriented SAXPY updates! (100% stride-1 AVX-512!)
            for (int i = m - 1; i >= 0; --i) {
                const float* __restrict__ tir = Tr + (size_t)i * ldT;
                const float* __restrict__ tii = Ti + (size_t)i * ldT;
                float dr = tir[i] + sjjr;
                float di = tii[i] + sjji;
                float mag2 = dr * dr + di * di;
                if (mag2 == 0.0f) return false;
                float inv = 1.0f / mag2;
                float yr = (cjr[i] * dr + cji[i] * di) * inv;
                float yi = (cji[i] * dr - cjr[i] * di) * inv;
                cjr[i] = yr; cji[i] = yi;
                // Update cjr[0..i-1], cji[0..i-1] -= T[0..i-1, i] * y_i (CONTIGUOUS stride-1 AVX-512!)
                #pragma GCC ivdep
                for (int r = 0; r < i; ++r) {
                    cjr[r] -= tir[r] * yr - tii[r] * yi;
                    cji[r] -= tir[r] * yi + tii[r] * yr;
                }
            }
        }
        return true;
    }

    if (n >= m) {
        int n1 = n / 2, n2 = n - n1;
        if (!blocked_trsyl_3m(Tr, Ti, Ts, ldT, Sr, Si, Ss, ldS, Cr, Ci, ldC, m, n1, Cs, Q1, Q2, Q3)) return false;
        // C2 -= C1 * S12 via 3M sgemm (ColMajor!)
        for (int j = 0; j < n1; ++j) {
            const float* cr = Cr + (size_t)j * ldC; const float* ci = Ci + (size_t)j * ldC;
            float* cs = Cs + (size_t)j * m;
            #pragma GCC ivdep
            for (int i = 0; i < m; ++i) cs[i] = cr[i] + ci[i];
        }
        const float* S12r = Sr + (size_t)n1 * ldS;
        const float* S12i = Si + (size_t)n1 * ldS;
        const float* S12s = Ss + (size_t)n1 * ldS;
        cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, n2, n1, 1.0f, Cr, ldC, S12r, ldS, 0.0f, Q1, m);
        cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, n2, n1, 1.0f, Ci, ldC, S12i, ldS, 0.0f, Q2, m);
        cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, n2, n1, 1.0f, Cs, m,   S12s, ldS, 0.0f, Q3, m);
        for (int j = 0; j < n2; ++j) {
            float* c2r = Cr + (size_t)(n1 + j) * ldC; float* c2i = Ci + (size_t)(n1 + j) * ldC;
            const float* q1 = Q1 + (size_t)j * m; const float* q2 = Q2 + (size_t)j * m; const float* q3 = Q3 + (size_t)j * m;
            #pragma GCC ivdep
            for (int i = 0; i < m; ++i) {
                c2r[i] -= (q1[i] - q2[i]);
                c2i[i] -= (q3[i] - q1[i] - q2[i]);
            }
        }
        return blocked_trsyl_3m(Tr, Ti, Ts, ldT,
                                Sr + (size_t)n1 * ldS + n1, Si + (size_t)n1 * ldS + n1, Ss + (size_t)n1 * ldS + n1, ldS,
                                Cr + (size_t)n1 * ldC, Ci + (size_t)n1 * ldC, ldC, m, n2, Cs, Q1, Q2, Q3);
    } else {
        int m1 = m / 2, m2 = m - m1;
        if (!blocked_trsyl_3m(Tr + (size_t)m1 * ldT + m1, Ti + (size_t)m1 * ldT + m1, Ts + (size_t)m1 * ldT + m1, ldT,
                              Sr, Si, Ss, ldS, Cr + m1, Ci + m1, ldC, m2, n, Cs, Q1, Q2, Q3)) return false;
        // C1 -= T12 * C2 via 3M sgemm (ColMajor!)
        for (int j = 0; j < n; ++j) {
            const float* c2r = Cr + (size_t)j * ldC + m1; const float* c2i = Ci + (size_t)j * ldC + m1;
            float* cs = Cs + (size_t)j * m2;
            #pragma GCC ivdep
            for (int i = 0; i < m2; ++i) cs[i] = c2r[i] + c2i[i];
        }
        const float* T12r = Tr + (size_t)m1 * ldT;
        const float* T12i = Ti + (size_t)m1 * ldT;
        const float* T12s = Ts + (size_t)m1 * ldT;
        cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m1, n, m2, 1.0f, T12r, ldT, Cr + m1, ldC, 0.0f, Q1, m1);
        cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m1, n, m2, 1.0f, T12i, ldT, Ci + m1, ldC, 0.0f, Q2, m1);
        cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m1, n, m2, 1.0f, T12s, ldT, Cs,      m2,  0.0f, Q3, m1);
        for (int j = 0; j < n; ++j) {
            float* c1r = Cr + (size_t)j * ldC; float* c1i = Ci + (size_t)j * ldC;
            const float* q1 = Q1 + (size_t)j * m1; const float* q2 = Q2 + (size_t)j * m1; const float* q3 = Q3 + (size_t)j * m1;
            #pragma GCC ivdep
            for (int i = 0; i < m1; ++i) {
                c1r[i] -= (q1[i] - q2[i]);
                c1i[i] -= (q3[i] - q1[i] - q2[i]);
            }
        }
        return blocked_trsyl_3m(Tr, Ti, Ts, ldT, Sr, Si, Ss, ldS, Cr, Ci, ldC, m1, n, Cs, Q1, Q2, Q3);
    }
}

// 3M complex float32 GEMM (ColMajor): C = op(A) * op(B)
// Pre-split: Ar, Ai, As (where As = Ar + Ai if NoTrans/Trans, or Ar - Ai if ConjTrans!)
static inline void gemm3m_f32(CBLAS_TRANSPOSE tA, bool conjA, CBLAS_TRANSPOSE tB, bool conjB,
                              int M, int N, int K,
                              const float* Ar, const float* Ai, const float* As, int ldA,
                              const float* Br, const float* Bi, const float* Bs, int ldB,
                              float* Cr, float* Ci, float* Q1, float* Q2, float* Q3) {
    float sA = conjA ? -1.0f : 1.0f;
    float sB = conjB ? -1.0f : 1.0f;
    // (Ar + i*sA*Ai) * (Br + i*sB*Bi):
    // Re = Ar*Br - (sA*sB)*Ai*Bi = Q1 - Q2 where Q2 = (sA*sB)*Ai*Bi
    // Im = sA*Ai*Br + sB*Ar*Bi = Q3 - Q1 - Q2 where Q3 = (Ar + sA*Ai)*(Br + sB*Bi)
    cblas_sgemm(CblasColMajor, tA, tB, M, N, K, 1.0f,    Ar, ldA, Br, ldB, 0.0f, Q1, M);
    cblas_sgemm(CblasColMajor, tA, tB, M, N, K, sA * sB, Ai, ldA, Bi, ldB, 0.0f, Q2, M);
    cblas_sgemm(CblasColMajor, tA, tB, M, N, K, 1.0f,    As, ldA, Bs, ldB, 0.0f, Q3, M);
    size_t mn = (size_t)M * N;
    #pragma GCC ivdep
    for (size_t i = 0; i < mn; ++i) {
        Cr[i] = Q1[i] - Q2[i];
        Ci[i] = Q3[i] - Q1[i] - Q2[i];
    }
}

static void compute_residual_f64(int m, int n,
                                 const double* Ar, const double* Ai, const double* As,
                                 const double* Br, const double* Bi, const double* Bs,
                                 const c128* Q_col, const c128* X_col,
                                 c128* R_col,
                                 double* Xr, double* Xi, double* Xs,
                                 double* P1, double* P2, double* P3) {
    size_t mn = (size_t)m * n;
    for (size_t i = 0; i < mn; ++i) {
        double r = X_col[i].real(), im = X_col[i].imag();
        Xr[i] = r; Xi[i] = im; Xs[i] = r + im;
    }
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, n, m, 1.0, Ar, m, Xr, m, 0.0, P1, m);
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, n, m, 1.0, Ai, m, Xi, m, 0.0, P2, m);
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, n, m, 1.0, As, m, Xs, m, 0.0, P3, m);
    for (size_t i = 0; i < mn; ++i)
        R_col[i] = c128(Q_col[i].real() - (P1[i] - P2[i]), Q_col[i].imag() - (P3[i] - P1[i] - P2[i]));
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, n, n, 1.0, Xr, m, Br, n, 0.0, P1, m);
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, n, n, 1.0, Xi, m, Bi, n, 0.0, P2, m);
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, n, n, 1.0, Xs, m, Bs, n, 0.0, P3, m);
    for (size_t i = 0; i < mn; ++i)
        R_col[i] = c128(R_col[i].real() - (P1[i] - P2[i]), R_col[i].imag() - (P3[i] - P1[i] - P2[i]));
}

static PyObject* solve_sylvester_fast(PyObject* self, PyObject* args) {
    PyObject *A_obj, *B_obj, *Q_obj;
    if (!PyArg_ParseTuple(args, "OOO", &A_obj, &B_obj, &Q_obj)) return nullptr;

    PyArrayObject* A_arr = (PyArrayObject*)PyArray_FROM_OTF(A_obj, NPY_COMPLEX128, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    PyArrayObject* B_arr = (PyArrayObject*)PyArray_FROM_OTF(B_obj, NPY_COMPLEX128, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    PyArrayObject* Q_arr = (PyArrayObject*)PyArray_FROM_OTF(Q_obj, NPY_COMPLEX128, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!A_arr || !B_arr || !Q_arr) {
        Py_XDECREF(A_arr); Py_XDECREF(B_arr); Py_XDECREF(Q_arr);
        return nullptr;
    }

    int m = (int)PyArray_DIM(A_arr, 0);
    int n = (int)PyArray_DIM(B_arr, 0);
    if (m < 8 || n < 8) {
        Py_DECREF(A_arr); Py_DECREF(B_arr); Py_DECREF(Q_arr);
        Py_RETURN_NONE;
    }

    g_w.ensure(m, n, 112);

    const c128* A128 = (const c128*)PyArray_DATA(A_arr);
    const c128* B128 = (const c128*)PyArray_DATA(B_arr);
    const c128* Q128 = (const c128*)PyArray_DATA(Q_arr);

    c64* A32 = g_w.A32.data(); c64* B32 = g_w.B32.data();
    double *Ar = g_w.Ar.data(), *Ai = g_w.Ai.data(), *As = g_w.As.data();
    double *Br = g_w.Br.data(), *Bi = g_w.Bi.data(), *Bs = g_w.Bs.data();
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) {
            c128 z = A128[(size_t)i * m + j];
            size_t idx = (size_t)j * m + i;
            A32[idx] = c64((float)z.real(), (float)z.imag());
            Ar[idx] = z.real(); Ai[idx] = z.imag(); As[idx] = z.real() + z.imag();
        }
    }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            c128 z = B128[(size_t)i * n + j];
            size_t idx = (size_t)j * n + i;
            B32[idx] = c64((float)z.real(), (float)z.imag());
            Br[idx] = z.real(); Bi[idx] = z.imag(); Bs[idx] = z.real() + z.imag();
        }
    }

    int max_mn = std::max(m, n);
    int ilo = 1, ihi = m, info = 0;
    int lwork = max_mn * 64;
    c64* tauA = g_w.tauA.data(); c64* tauB = g_w.tauB.data(); c64* work = g_w.work.data();

    // Turn on FTZ/DAZ for float32 Schur + Bartels-Stewart solves (restored before float64 / exit!)
    unsigned int old_mxcsr = _mm_getcsr();
    _mm_setcsr(old_mxcsr | 0x8040u);

    // 1. A -> Hessenberg + 3M Multishift-AED Schur
    call_cgehrd(m, ilo, ihi, A32, m, tauA, work, lwork, &info);
    if (info != 0) { _mm_setcsr(old_mxcsr); Py_DECREF(A_arr); Py_DECREF(B_arr); Py_DECREF(Q_arr); Py_RETURN_NONE; }

    float *Hr = g_w.Hr.data(), *Hi = g_w.Hi.data(), *Vr = g_w.Vr.data(), *Vi = g_w.Vi.data();
    std::memset(Hr, 0, (size_t)m * m * sizeof(float));
    std::memset(Hi, 0, (size_t)m * m * sizeof(float));
    for (int i = 0; i < m; ++i)
        for (int j = std::max(0, i - 1); j < m; ++j) {
            c64 z = A32[(size_t)j * m + i];
            Hr[(size_t)i * m + j] = z.real();
            Hi[(size_t)i * m + j] = z.imag();
        }
    if (!multishift_qr_aed_3m(m, Hr, Hi, Vr, Vi)) {
        _mm_setcsr(old_mxcsr); Py_DECREF(A_arr); Py_DECREF(B_arr); Py_DECREF(Q_arr); Py_RETURN_NONE;
    }

    float *Tr = g_w.Tr.data(), *Ti = g_w.Ti.data(), *Ts = g_w.Ts.data();
    std::memset(Tr, 0, (size_t)m * m * sizeof(float));
    std::memset(Ti, 0, (size_t)m * m * sizeof(float));
    std::memset(Ts, 0, (size_t)m * m * sizeof(float));
    c64* U_col = g_w.U_col.data();
    for (int j = 0; j < m; ++j) {
        for (int i = 0; i <= j; ++i) {
            float r = Hr[(size_t)i * m + j], im = Hi[(size_t)i * m + j];
            size_t idx = (size_t)j * m + i;
            Tr[idx] = r; Ti[idx] = im; Ts[idx] = r + im;
        }
        for (int i = 0; i < m; ++i) U_col[(size_t)j * m + i] = c64(Vr[(size_t)i * m + j], Vi[(size_t)i * m + j]);
    }
    call_cunmhr('L', 'N', m, m, ilo, ihi, A32, m, tauA, U_col, m, work, lwork, &info);
    if (info != 0) { _mm_setcsr(old_mxcsr); Py_DECREF(A_arr); Py_DECREF(B_arr); Py_DECREF(Q_arr); Py_RETURN_NONE; }

    // Pre-split U_col ONCE for fast 3M sgemm!
    float *U_r = g_w.U_r.data(), *U_i = g_w.U_i.data(), *U_s = g_w.U_s.data(), *U_d = g_w.U_d.data();
    for (size_t k = 0; k < (size_t)m * m; ++k) {
        float r = U_col[k].real(), im = U_col[k].imag();
        U_r[k] = r; U_i[k] = im; U_s[k] = r + im; U_d[k] = r - im;
    }

    // 2. B -> Hessenberg + 3M Multishift-AED Schur
    ihi = n;
    call_cgehrd(n, ilo, ihi, B32, n, tauB, work, lwork, &info);
    if (info != 0) { _mm_setcsr(old_mxcsr); Py_DECREF(A_arr); Py_DECREF(B_arr); Py_DECREF(Q_arr); Py_RETURN_NONE; }

    std::memset(Hr, 0, (size_t)n * n * sizeof(float));
    std::memset(Hi, 0, (size_t)n * n * sizeof(float));
    for (int i = 0; i < n; ++i)
        for (int j = std::max(0, i - 1); j < n; ++j) {
            c64 z = B32[(size_t)j * n + i];
            Hr[(size_t)i * n + j] = z.real();
            Hi[(size_t)i * n + j] = z.imag();
        }
    if (!multishift_qr_aed_3m(n, Hr, Hi, Vr, Vi)) {
        _mm_setcsr(old_mxcsr); Py_DECREF(A_arr); Py_DECREF(B_arr); Py_DECREF(Q_arr); Py_RETURN_NONE;
    }

    float *Sr = g_w.Sr.data(), *Si = g_w.Si.data(), *Ss = g_w.Ss.data();
    std::memset(Sr, 0, (size_t)n * n * sizeof(float));
    std::memset(Si, 0, (size_t)n * n * sizeof(float));
    std::memset(Ss, 0, (size_t)n * n * sizeof(float));
    c64* V_col = g_w.V_col.data();
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i <= j; ++i) {
            float r = Hr[(size_t)i * n + j], im = Hi[(size_t)i * n + j];
            size_t idx = (size_t)j * n + i;
            Sr[idx] = r; Si[idx] = im; Ss[idx] = r + im;
        }
        for (int i = 0; i < n; ++i) V_col[(size_t)j * n + i] = c64(Vr[(size_t)i * n + j], Vi[(size_t)i * n + j]);
    }
    call_cunmhr('L', 'N', n, n, ilo, ihi, B32, n, tauB, V_col, n, work, lwork, &info);
    if (info != 0) { _mm_setcsr(old_mxcsr); Py_DECREF(A_arr); Py_DECREF(B_arr); Py_DECREF(Q_arr); Py_RETURN_NONE; }

    float *V_r = g_w.V_r.data(), *V_i = g_w.V_i.data(), *V_s = g_w.V_s.data(), *V_d = g_w.V_d.data();
    for (size_t k = 0; k < (size_t)n * n; ++k) {
        float r = V_col[k].real(), im = V_col[k].imag();
        V_r[k] = r; V_i[k] = im; V_s[k] = r + im; V_d[k] = r - im;
    }

    // 3. Bartels-Stewart Pass 0 + 2 exact float64 refinements using pre-split 3M sgemm & 3M trsyl!
    size_t mn = (size_t)m * n;
    c128 *Q_col = g_w.Q_col.data(), *X_col = g_w.X_col.data(), *R_col = g_w.R_col.data();
    float *Cr = g_w.Cr.data(), *Ci = g_w.Ci.data(), *Cs = g_w.Cs.data();
    float *Dr = g_w.Dr.data(), *Di = g_w.Di.data(), *Ds = g_w.Ds.data();
    float *Q1 = g_w.Q1.data(), *Q2 = g_w.Q2.data(), *Q3 = g_w.Q3.data();

    double q_norm2 = 0.0;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            c128 z = Q128[(size_t)i * n + j];
            size_t idx = (size_t)j * m + i;
            Q_col[idx] = z;
            float r = (float)z.real(), im = (float)z.imag();
            Cr[idx] = r; Ci[idx] = im; Cs[idx] = r + im;
            q_norm2 += std::norm(z);
        }
    }

    // Input in (Cr, Ci, Cs) -> output dX in (Cr, Ci)
    auto solve_bs_3m = [&]() -> bool {
        // D = U^H * C  (U^H uses U_d = U_r - U_i, C uses Cs = Cr + Ci)
        gemm3m_f32(CblasTrans, true, CblasNoTrans, false, m, n, m,
                   U_r, U_i, U_d, m, Cr, Ci, Cs, m, Dr, Di, Q1, Q2, Q3);
        #pragma GCC ivdep
        for (size_t k = 0; k < mn; ++k) Ds[k] = Dr[k] + Di[k];
        // C = D * V
        gemm3m_f32(CblasNoTrans, false, CblasNoTrans, false, m, n, n,
                   Dr, Di, Ds, m, V_r, V_i, V_s, n, Cr, Ci, Q1, Q2, Q3);
        // Solve T * Y + Y * S = C in-place on (Cr, Ci)
        if (!blocked_trsyl_3m(Tr, Ti, Ts, m, Sr, Si, Ss, n, Cr, Ci, m, m, n, Cs, Q1, Q2, Q3)) return false;
        #pragma GCC ivdep
        for (size_t k = 0; k < mn; ++k) Cs[k] = Cr[k] + Ci[k];
        // D = U * Y
        gemm3m_f32(CblasNoTrans, false, CblasNoTrans, false, m, n, m,
                   U_r, U_i, U_s, m, Cr, Ci, Cs, m, Dr, Di, Q1, Q2, Q3);
        #pragma GCC ivdep
        for (size_t k = 0; k < mn; ++k) Ds[k] = Dr[k] + Di[k];
        // C = D * V^H  (V^H uses V_d = V_r - V_i)
        gemm3m_f32(CblasNoTrans, false, CblasTrans, true, m, n, n,
                   Dr, Di, Ds, m, V_r, V_i, V_d, n, Cr, Ci, Q1, Q2, Q3);
        return true;
    };

    if (!solve_bs_3m()) {
        _mm_setcsr(old_mxcsr); Py_DECREF(A_arr); Py_DECREF(B_arr); Py_DECREF(Q_arr); Py_RETURN_NONE;
    }
    for (size_t i = 0; i < mn; ++i) X_col[i] = c128((double)Cr[i], (double)Ci[i]);

    double *Xr = g_w.Xr.data(), *Xi = g_w.Xi.data(), *Xs = g_w.Xs.data();
    double *P1 = g_w.P1.data(), *P2 = g_w.P2.data(), *P3 = g_w.P3.data();

    // Refine 1
    _mm_setcsr(old_mxcsr);
    compute_residual_f64(m, n, Ar, Ai, As, Br, Bi, Bs, Q_col, X_col, R_col, Xr, Xi, Xs, P1, P2, P3);
    double r1_max = 0.0;
    for (size_t i = 0; i < mn; ++i) {
        double v = std::fabs(R_col[i].real()) + std::fabs(R_col[i].imag());
        if (v > r1_max) r1_max = v;
    }
    if (r1_max > 1e-13 * std::sqrt(q_norm2 + 1e-30)) {
        _mm_setcsr(old_mxcsr | 0x8040u);
        double scale1 = r1_max, inv_s1 = 1.0 / scale1;
        for (size_t i = 0; i < mn; ++i) {
            float r = (float)(R_col[i].real() * inv_s1), im = (float)(R_col[i].imag() * inv_s1);
            Cr[i] = r; Ci[i] = im; Cs[i] = r + im;
        }
        if (!solve_bs_3m()) {
            _mm_setcsr(old_mxcsr); Py_DECREF(A_arr); Py_DECREF(B_arr); Py_DECREF(Q_arr); Py_RETURN_NONE;
        }
        for (size_t i = 0; i < mn; ++i) X_col[i] += c128((double)Cr[i] * scale1, (double)Ci[i] * scale1);

        // Refine 2
        _mm_setcsr(old_mxcsr);
        compute_residual_f64(m, n, Ar, Ai, As, Br, Bi, Bs, Q_col, X_col, R_col, Xr, Xi, Xs, P1, P2, P3);
        double r2_max = 0.0;
        for (size_t i = 0; i < mn; ++i) {
            double v = std::fabs(R_col[i].real()) + std::fabs(R_col[i].imag());
            if (v > r2_max) r2_max = v;
        }
        double x_norm2 = 0.0, dx2_norm2 = 0.0;
        if (r2_max > 1e-13 * std::sqrt(q_norm2 + 1e-30)) {
            _mm_setcsr(old_mxcsr | 0x8040u);
            double scale2 = r2_max, inv_s2 = 1.0 / scale2;
            for (size_t i = 0; i < mn; ++i) {
                float r = (float)(R_col[i].real() * inv_s2), im = (float)(R_col[i].imag() * inv_s2);
                Cr[i] = r; Ci[i] = im; Cs[i] = r + im;
            }
            if (!solve_bs_3m()) {
                _mm_setcsr(old_mxcsr); Py_DECREF(A_arr); Py_DECREF(B_arr); Py_DECREF(Q_arr); Py_RETURN_NONE;
            }
            for (size_t i = 0; i < mn; ++i) {
                double dxr = (double)Cr[i] * scale2, dxi = (double)Ci[i] * scale2;
                X_col[i] += c128(dxr, dxi);
                dx2_norm2 += dxr * dxr + dxi * dxi;
                x_norm2 += std::norm(X_col[i]);
            }
            _mm_setcsr(old_mxcsr);
        }
        if (dx2_norm2 > 1e-12 * (x_norm2 + 1e-30) || r2_max > 0.01 * r1_max) {
            bool converged = false;
            for (int extra = 0; extra < 4; ++extra) {
                compute_residual_f64(m, n, Ar, Ai, As, Br, Bi, Bs, Q_col, X_col, R_col, Xr, Xi, Xs, P1, P2, P3);
                double rm = 0.0, qm = 0.0;
                for (size_t i = 0; i < mn; ++i) {
                    double v = std::fabs(R_col[i].real()) + std::fabs(R_col[i].imag());
                    double qv = std::fabs(Q_col[i].real()) + std::fabs(Q_col[i].imag());
                    if (v > rm) rm = v;
                    if (qv > qm) qm = qv;
                }
                if (rm <= 1e-10 * (qm + 1.0)) { converged = true; break; }
                _mm_setcsr(old_mxcsr | 0x8040u);
                double inv_s = 1.0 / rm;
                for (size_t i = 0; i < mn; ++i) {
                    float r = (float)(R_col[i].real() * inv_s), im = (float)(R_col[i].imag() * inv_s);
                    Cr[i] = r; Ci[i] = im; Cs[i] = r + im;
                }
                if (!solve_bs_3m()) {
                    _mm_setcsr(old_mxcsr); Py_DECREF(A_arr); Py_DECREF(B_arr); Py_DECREF(Q_arr); Py_RETURN_NONE;
                }
                for (size_t i = 0; i < mn; ++i) X_col[i] += c128((double)Cr[i] * rm, (double)Ci[i] * rm);
                _mm_setcsr(old_mxcsr);
            }
            if (!converged) {
                compute_residual_f64(m, n, Ar, Ai, As, Br, Bi, Bs, Q_col, X_col, R_col, Xr, Xi, Xs, P1, P2, P3);
                double rm = 0.0;
                for (size_t i = 0; i < mn; ++i) {
                    double v = std::fabs(R_col[i].real()) + std::fabs(R_col[i].imag());
                    if (v > rm) rm = v;
                }
                if (!std::isfinite(rm) || rm > 1e-7 * (std::sqrt(q_norm2) + 1.0)) {
                    Py_DECREF(A_arr); Py_DECREF(B_arr); Py_DECREF(Q_arr); Py_RETURN_NONE;
                }
            }
        }
    }

    npy_intp x_dims[2] = {m, n};
    PyArrayObject* X_arr = (PyArrayObject*)PyArray_SimpleNew(2, x_dims, NPY_COMPLEX128);
    if (!X_arr) { Py_DECREF(A_arr); Py_DECREF(B_arr); Py_DECREF(Q_arr); return nullptr; }
    c128* X128 = (c128*)PyArray_DATA(X_arr);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
            X128[(size_t)i * n + j] = X_col[(size_t)j * m + i];

    Py_DECREF(A_arr); Py_DECREF(B_arr); Py_DECREF(Q_arr);
    return (PyObject*)X_arr;
}

static PyMethodDef Methods[] = {
    {"solve_sylvester_fast", solve_sylvester_fast, METH_VARARGS, "3M-sgemm Multishift-AED Bartels-Stewart Sylvester solver"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_sylv_ext", nullptr, -1, Methods
};

PyMODINIT_FUNC PyInit__sylv_ext(void) {
    import_array();
    init_scipy_lapack();
    return PyModule_Create(&moduledef);
}
