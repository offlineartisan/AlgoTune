#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

// Cache-friendly row-major scan: reads each row of X ONCE sequentially, avoiding 32KB L1 stride thrashing!
static inline void extract_cols_blocked(
    const double* __restrict__ X, int m, int d,
    const int* __restrict__ new_cols, int n_new,
    double* __restrict__ X_W_dst, double* __restrict__ norms_dst
) {
    for (int k = 0; k < n_new; ++k) norms_dst[k] = 0.0;
    // Process in column blocks of 64 so destination columns stay in L1/TLB while X is read sequentially!
    constexpr int BK = 64;
    for (int k0 = 0; k0 < n_new; k0 += BK) {
        int k1 = (k0 + BK < n_new) ? (k0 + BK) : n_new;
        for (int i = 0; i < m; ++i) {
            const double* __restrict__ row = X + (size_t)i * d;
            for (int k = k0; k < k1; ++k) {
                double v = row[new_cols[k]];
                X_W_dst[(size_t)k * m + i] = v;
                norms_dst[k] += v * v;
            }
        }
    }
}

static inline double fast_dot_avx(const double* __restrict__ a, const double* __restrict__ b, int n) {
    __m512d s0 = _mm512_setzero_pd();
    __m512d s1 = _mm512_setzero_pd();
    __m512d s2 = _mm512_setzero_pd();
    __m512d s3 = _mm512_setzero_pd();
    int i = 0;
    int n32 = n & ~31;
    for (; i < n32; i += 32) {
        s0 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i),      _mm512_loadu_pd(b + i),      s0);
        s1 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i + 8),  _mm512_loadu_pd(b + i + 8),  s1);
        s2 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i + 16), _mm512_loadu_pd(b + i + 16), s2);
        s3 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i + 24), _mm512_loadu_pd(b + i + 24), s3);
    }
    s0 = _mm512_add_pd(_mm512_add_pd(s0, s1), _mm512_add_pd(s2, s3));
    for (; i + 8 <= n; i += 8) {
        s0 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i), _mm512_loadu_pd(b + i), s0);
    }
    double sum = _mm512_reduce_add_pd(s0);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

static inline void fast_axpy_avx(double* __restrict__ y, double alpha, const double* __restrict__ x, int n) {
    __m512d va = _mm512_set1_pd(alpha);
    int i = 0;
    int n32 = n & ~31;
    for (; i < n32; i += 32) {
        _mm512_storeu_pd(y + i,      _mm512_fmadd_pd(va, _mm512_loadu_pd(x + i),      _mm512_loadu_pd(y + i)));
        _mm512_storeu_pd(y + i + 8,  _mm512_fmadd_pd(va, _mm512_loadu_pd(x + i + 8),  _mm512_loadu_pd(y + i + 8)));
        _mm512_storeu_pd(y + i + 16, _mm512_fmadd_pd(va, _mm512_loadu_pd(x + i + 16), _mm512_loadu_pd(y + i + 16)));
        _mm512_storeu_pd(y + i + 24, _mm512_fmadd_pd(va, _mm512_loadu_pd(x + i + 24), _mm512_loadu_pd(y + i + 24)));
    }
    for (; i + 8 <= n; i += 8) {
        _mm512_storeu_pd(y + i, _mm512_fmadd_pd(va, _mm512_loadu_pd(x + i), _mm512_loadu_pd(y + i)));
    }
    for (; i < n; ++i) y[i] += alpha * x[i];
}

static inline void cd_solve_avx(
    const double* __restrict__ X_W, const double* __restrict__ norms,
    int m, int w_size,
    double* __restrict__ w_W, double* __restrict__ r,
    double lam, double inner_tol, int max_iter,
    int* __restrict__ active_idx, int do_full_first
) {
    int n_act = 0;
    if (!do_full_first) {
        for (int k = 0; k < w_size; ++k) {
            if (w_W[k] != 0.0) active_idx[n_act++] = k;
        }
    }

    int active_only = do_full_first ? 0 : (n_act > 0 ? 1 : 0);

    for (int it = 0; it < max_iter; ++it) {
        double max_diff = 0.0;
        if (!active_only) {
            n_act = 0;
            for (int k = 0; k < w_size; ++k) {
                double nk = norms[k];
                if (nk <= 1e-18) continue;
                double ow = w_W[k];
                const double* __restrict__ xk = X_W + (size_t)k * m;
                double dot = fast_dot_avx(xk, r, m) + nk * ow;
                double nw = 0.0;
                if (dot > lam) nw = (dot - lam) / nk;
                else if (dot < -lam) nw = (dot + lam) / nk;
                if (nw != 0.0) active_idx[n_act++] = k;
                double dw = nw - ow;
                if (dw != 0.0) {
                    w_W[k] = nw;
                    fast_axpy_avx(r, -dw, xk, m);
                    double diff = std::fabs(dw) * nk;
                    if (diff > max_diff) max_diff = diff;
                }
            }
            if (max_diff <= inner_tol) break;
            active_only = 1;
        } else {
            for (int idx = 0; idx < n_act; ++idx) {
                int k = active_idx[idx];
                double nk = norms[k];
                double ow = w_W[k];
                const double* __restrict__ xk = X_W + (size_t)k * m;
                double dot = fast_dot_avx(xk, r, m) + nk * ow;
                double nw = 0.0;
                if (dot > lam) nw = (dot - lam) / nk;
                else if (dot < -lam) nw = (dot + lam) / nk;
                double dw = nw - ow;
                if (dw != 0.0) {
                    w_W[k] = nw;
                    fast_axpy_avx(r, -dw, xk, m);
                    double diff = std::fabs(dw) * nk;
                    if (diff > max_diff) max_diff = diff;
                }
            }
            if (max_diff <= inner_tol) {
                active_only = 0;
            }
        }
    }
}
