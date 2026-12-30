#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

static inline void hh_gen(const double *__restrict__ x, int len, double *__restrict__ v_out, double &beta_out, double &tau_out) {
    double x0 = x[0];
    double sigma = 0.0;
    for (int i = 1; i < len; ++i) sigma += x[i] * x[i];
    v_out[0] = 1.0;
    if (sigma == 0.0) {
        beta_out = x0;
        tau_out = 0.0;
        for (int i = 1; i < len; ++i) v_out[i] = 0.0;
        return;
    }
    double norm = std::sqrt(x0 * x0 + sigma);
    double beta = (x0 <= 0.0) ? norm : -norm;
    double denom = x0 - beta;
    double inv_d = 1.0 / denom;
    for (int i = 1; i < len; ++i) v_out[i] = x[i] * inv_d;
    tau_out = -denom / beta;
    beta_out = beta;
}

template <int B>
static inline void chase_step_full(double *__restrict__ bp, int LDB, int n, int k, int s) {
    const int i1 = k + 1 + s * B;
    if (i1 >= n - 1) return;
    const int i2 = std::min(n - 1, i1 + B - 1);
    const int len = i2 - i1 + 1;
    if (len <= 1) return;

    const int rcol = (s == 0) ? k : (i1 - B);
    const int roff = i1 - rcol;
    double *col_ptr = bp + (size_t)rcol * LDB + roff;

    alignas(64) double v[B];
    double beta = 0.0, tau = 0.0;
    hh_gen(col_ptr, len, v, beta, tau);
    col_ptr[0] = beta;
    for (int i = 1; i < len; ++i) col_ptr[i] = 0.0;
    if (tau == 0.0) return;

    const int j1 = i2 + 1;
    const int j2 = std::min(n - 1, i2 + B);
    const int mlen = j2 - j1 + 1;

    if (len == B) {
        if (s > 0) {
            for (int c = rcol + 1; c < i1; ++c) {
                double *__restrict__ cp = bp + (size_t)c * LDB + (i1 - c);
                double dot = 0.0;
                #pragma GCC ivdep
                for (int r = 0; r < B; ++r) dot += v[r] * cp[r];
                const double alpha = tau * dot;
                #pragma GCC ivdep
                for (int r = 0; r < B; ++r) cp[r] -= alpha * v[r];
            }
        }

        alignas(64) double p[B];
        alignas(64) double w[B];
        for (int r = 0; r < B; ++r) p[r] = 0.0;
        for (int c = 0; c < B; ++c) {
            const double *__restrict__ src = bp + (size_t)(i1 + c) * LDB;
            const double vc = v[c];
            double acc = src[0] * vc;
            #pragma GCC ivdep
            for (int r = c + 1; r < B; ++r) {
                double val = src[r - c];
                p[r] += val * vc;
                acc += val * v[r];
            }
            p[c] += acc;
        }
        double vtp = 0.0;
        #pragma GCC ivdep
        for (int r = 0; r < B; ++r) {
            p[r] *= tau;
            vtp += v[r] * p[r];
        }
        const double half_tau_vtp = 0.5 * tau * vtp;
        #pragma GCC ivdep
        for (int r = 0; r < B; ++r) w[r] = p[r] - half_tau_vtp * v[r];

        for (int c = 0; c < B; ++c) {
            double *__restrict__ dst = bp + (size_t)(i1 + c) * LDB;
            const double vc = v[c], wc = w[c];
            #pragma GCC ivdep
            for (int r = c; r < B; ++r) {
                dst[r - c] -= v[r] * wc + w[r] * vc;
            }
        }

        if (mlen == B) {
            alignas(64) double tmp[B];
            for (int r = 0; r < B; ++r) tmp[r] = 0.0;
            for (int c = 0; c < B; ++c) {
                const double *__restrict__ cp = bp + (size_t)(i1 + c) * LDB + (B - c);
                const double vc = v[c];
                #pragma GCC ivdep
                for (int r = 0; r < B; ++r) tmp[r] += cp[r] * vc;
            }
            for (int c = 0; c < B; ++c) {
                double *__restrict__ cp = bp + (size_t)(i1 + c) * LDB + (B - c);
                const double tvc = tau * v[c];
                #pragma GCC ivdep
                for (int r = 0; r < B; ++r) cp[r] -= tmp[r] * tvc;
            }
        } else if (mlen > 0) {
            alignas(64) double tmp[B];
            for (int r = 0; r < mlen; ++r) tmp[r] = 0.0;
            for (int c = 0; c < B; ++c) {
                const double *__restrict__ cp = bp + (size_t)(i1 + c) * LDB + (j1 - (i1 + c));
                const double vc = v[c];
                #pragma GCC ivdep
                for (int r = 0; r < mlen; ++r) tmp[r] += cp[r] * vc;
            }
            for (int c = 0; c < B; ++c) {
                double *__restrict__ cp = bp + (size_t)(i1 + c) * LDB + (j1 - (i1 + c));
                const double tvc = tau * v[c];
                #pragma GCC ivdep
                for (int r = 0; r < mlen; ++r) cp[r] -= tmp[r] * tvc;
            }
        }
    } else {
        if (s > 0) {
            for (int c = rcol + 1; c < i1; ++c) {
                double *__restrict__ cp = bp + (size_t)c * LDB + (i1 - c);
                double dot = 0.0;
                for (int r = 0; r < len; ++r) dot += v[r] * cp[r];
                const double alpha = tau * dot;
                for (int r = 0; r < len; ++r) cp[r] -= alpha * v[r];
            }
        }
        alignas(64) double p[B];
        alignas(64) double w[B];
        for (int r = 0; r < len; ++r) p[r] = 0.0;
        for (int c = 0; c < len; ++c) {
            const double *__restrict__ src = bp + (size_t)(i1 + c) * LDB;
            const double vc = v[c];
            double acc = src[0] * vc;
            for (int r = c + 1; r < len; ++r) {
                double val = src[r - c];
                p[r] += val * vc;
                acc += val * v[r];
            }
            p[c] += acc;
        }
        double vtp = 0.0;
        for (int r = 0; r < len; ++r) { p[r] *= tau; vtp += v[r] * p[r]; }
        const double half_tau_vtp = 0.5 * tau * vtp;
        for (int r = 0; r < len; ++r) w[r] = p[r] - half_tau_vtp * v[r];
        for (int c = 0; c < len; ++c) {
            double *__restrict__ dst = bp + (size_t)(i1 + c) * LDB;
            const double vc = v[c], wc = w[c];
            for (int r = c; r < len; ++r) dst[r - c] -= v[r] * wc + w[r] * vc;
        }
    }
}

template <int B>
static void sym_band_to_tridiag_tmpl(const double *A, int lda, int n, double *D, double *E) {
    int ldb = ((2 * B + 7) & ~7);
    if ((ldb & 15) == 0) ldb += 8;
    const int LDB = ldb;

    static std::vector<double> buf;
    if (buf.size() < (size_t)n * (size_t)LDB) buf.resize((size_t)n * (size_t)LDB);
    double *__restrict__ bp = buf.data();
    std::memset(bp, 0, (size_t)n * (size_t)LDB * sizeof(double));
    for (int j = 0; j < n; ++j) {
        int max_r = std::min(n - j, B + 1);
        std::memcpy(bp + (size_t)j * LDB, A + (size_t)j * lda + j, (size_t)max_r * sizeof(double));
    }

    constexpr int T = 16;
    const int total_sweeps = n - 2;
    for (int k0 = 0; k0 < total_sweeps; k0 += T) {
        const int t_cnt = std::min(T, total_sweeps - k0);
        const int max_s = (n - 2 - (k0 + 1)) / B + 1;
        const int max_wave = max_s + 2 * (t_cnt - 1);
        for (int wave = 0; wave <= max_wave; ++wave) {
            const int dk_lo = std::max(0, (wave - max_s + 1) / 2);
            const int dk_hi = std::min(t_cnt - 1, wave / 2);
            for (int dk = dk_lo; dk <= dk_hi; ++dk) {
                chase_step_full<B>(bp, LDB, n, k0 + dk, wave - 2 * dk);
            }
        }
    }

    for (int j = 0; j < n; ++j) D[j] = bp[(size_t)j * LDB];
    for (int j = 0; j < n - 1; ++j) E[j] = bp[(size_t)j * LDB + 1];
}

static void sym_band_to_tridiag(const double *A, int lda, int n, int b, double *D, double *E) {
    if (n <= 0) return;
    if (n == 1) { D[0] = A[0]; return; }
    if (b == 16) { sym_band_to_tridiag_tmpl<16>(A, lda, n, D, E); return; }
    if (b == 24) { sym_band_to_tridiag_tmpl<24>(A, lda, n, D, E); return; }
    if (b == 32) { sym_band_to_tridiag_tmpl<32>(A, lda, n, D, E); return; }
    sym_band_to_tridiag_tmpl<24>(A, lda, n, D, E);
}
