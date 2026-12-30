#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <immintrin.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <limits>

static inline float l2_sq_f32(const float* __restrict a, const float* __restrict b, int D) {
    __m512 acc = _mm512_setzero_ps();
    int d = 0;
    for (; d + 16 <= D; d += 16) {
        __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(a + d), _mm512_loadu_ps(b + d));
        acc = _mm512_fmadd_ps(diff, diff, acc);
    }
    float s = _mm512_reduce_add_ps(acc);
    for (; d < D; ++d) {
        float diff = a[d] - b[d];
        s += diff * diff;
    }
    return s;
}

static inline void insert_topk(float* __restrict dists, int64_t* __restrict idxs, int k, float d, int64_t id) {
    if (d >= dists[k - 1]) return;
    int pos = k - 1;
    while (pos > 0 && d < dists[pos - 1]) {
        dists[pos] = dists[pos - 1];
        idxs[pos] = idxs[pos - 1];
        --pos;
    }
    dists[pos] = d;
    idxs[pos] = id;
}

static uint32_t* g_panels = nullptr;
static size_t    g_panels_cap = 0;
static float*    g_Pf32 = nullptr;
static size_t    g_Pf32_cap = 0;
static float*    g_Qf32 = nullptr;
static size_t    g_Qf32_cap = 0;

template <typename T>
static inline T* ensure_aligned(T*& ptr, size_t& cap, size_t need) {
    if (need > cap) {
        if (ptr) free(ptr);
        size_t bytes = ((need * sizeof(T) + 63) / 64) * 64;
        if (bytes < 64) bytes = 64;
        if (posix_memalign((void**)&ptr, 64, bytes) != 0) { ptr = nullptr; cap = 0; return nullptr; }
        cap = need;
    }
    return ptr;
}

// Ultra-fast 12-query x 16-point AVX-512 VNNI kernel:
// P panels are UNSIGNED uint8 (P_i8 + 127) -> 2nd operand of vpdpbusd (register vp)!
// Q vectors are SIGNED int8 -> 3rd operand of vpdpbusd with EMBEDDED {1to16} memory broadcast!
// Zero vpbroadcastd, zero vmovdqa64 copies, zero per-panel bias load!
template <int FIXED_K4>
static void scan_panels_vnni(
    int N, int M, int D, int k, int K4_rt,
    int init_panels, int N_panels,
    const uint32_t* __restrict panels,
    const int32_t* __restrict Q_i32,
    const float* __restrict p_n2,
    const float* __restrict q_n2,
    const float* __restrict q_neg2s,
    const float* __restrict q_margin_plus_bias,
    const float* __restrict P_raw,
    const float* __restrict Q_raw,
    int64_t* __restrict out_idx,
    float* __restrict out_dist
) {
    const int K4 = (FIXED_K4 > 0) ? FIXED_K4 : K4_rt;
    alignas(64) std::vector<int32_t> Q_blk(6 * K4);

    int j = 0;
    for (; j + 6 <= M; j += 6) {
        for (int t = 0; t < K4; ++t) {
            for (int r = 0; r < 6; ++r) {
                Q_blk[t * 6 + r] = Q_i32[(size_t)(j + r) * K4 + t];
            }
        }

        float thresh_adj[6];
        float neg2s[6];
        float q_const[6];
        float* d_out[6];
        int64_t* i_out[6];
        const float* qr[6];
        for (int r = 0; r < 6; ++r) {
            d_out[r] = out_dist + (size_t)(j + r) * k;
            i_out[r] = out_idx + (size_t)(j + r) * k;
            qr[r]    = Q_raw + (size_t)(j + r) * D;
            neg2s[r] = q_neg2s[j + r];
            q_const[r] = q_margin_plus_bias[j + r] - q_n2[j + r];
            thresh_adj[r] = d_out[r][k - 1] + q_const[r];
        }

        const int32_t* __restrict qb = Q_blk.data();
        const size_t panel_stride = (size_t)K4 * 16;

        int p = init_panels;
        for (; p + 2 <= N_panels; p += 2) {
            const int base_i0 = p * 16;
            const int base_i1 = base_i0 + 16;
            const uint32_t* p0_iter = panels + (size_t)p * panel_stride;
            const uint32_t* p1_iter = p0_iter + panel_stride;
            const int32_t* q_iter = qb;
            int64_t cnt = K4;

            __m512i a0, a1, a2, a3, a4, a5;
            __m512i b0, b1, b2, b3, b4, b5;

            // 6 queries x 32 points (2 panels): each query broadcast reused twice, zero register copies!
            __asm__ volatile(
                "vpxord %[a0], %[a0], %[a0]\n\t"
                "vpxord %[a1], %[a1], %[a1]\n\t"
                "vpxord %[a2], %[a2], %[a2]\n\t"
                "vpxord %[a3], %[a3], %[a3]\n\t"
                "vpxord %[a4], %[a4], %[a4]\n\t"
                "vpxord %[a5], %[a5], %[a5]\n\t"
                "vpxord %[b0], %[b0], %[b0]\n\t"
                "vpxord %[b1], %[b1], %[b1]\n\t"
                "vpxord %[b2], %[b2], %[b2]\n\t"
                "vpxord %[b3], %[b3], %[b3]\n\t"
                "vpxord %[b4], %[b4], %[b4]\n\t"
                "vpxord %[b5], %[b5], %[b5]\n\t"
                ".p2align 4\n\t"
                "1:\n\t"
                "vmovdqa32 (%[p0]), %%zmm30\n\t"
                "vmovdqa32 (%[p1]), %%zmm31\n\t"
                "vpbroadcastd  0(%[q]), %%zmm29\n\t"
                "vpdpbusd %%zmm29, %%zmm30, %[a0]\n\t"
                "vpdpbusd %%zmm29, %%zmm31, %[b0]\n\t"
                "vpbroadcastd  4(%[q]), %%zmm29\n\t"
                "vpdpbusd %%zmm29, %%zmm30, %[a1]\n\t"
                "vpdpbusd %%zmm29, %%zmm31, %[b1]\n\t"
                "vpbroadcastd  8(%[q]), %%zmm29\n\t"
                "vpdpbusd %%zmm29, %%zmm30, %[a2]\n\t"
                "vpdpbusd %%zmm29, %%zmm31, %[b2]\n\t"
                "vpbroadcastd 12(%[q]), %%zmm29\n\t"
                "vpdpbusd %%zmm29, %%zmm30, %[a3]\n\t"
                "vpdpbusd %%zmm29, %%zmm31, %[b3]\n\t"
                "vpbroadcastd 16(%[q]), %%zmm29\n\t"
                "vpdpbusd %%zmm29, %%zmm30, %[a4]\n\t"
                "vpdpbusd %%zmm29, %%zmm31, %[b4]\n\t"
                "vpbroadcastd 20(%[q]), %%zmm29\n\t"
                "vpdpbusd %%zmm29, %%zmm30, %[a5]\n\t"
                "vpdpbusd %%zmm29, %%zmm31, %[b5]\n\t"
                "addq $64, %[p0]\n\t"
                "addq $64, %[p1]\n\t"
                "addq $24, %[q]\n\t"
                "decq %[cnt]\n\t"
                "jnz 1b\n\t"
                : [a0] "=&v" (a0), [a1] "=&v" (a1), [a2] "=&v" (a2),
                  [a3] "=&v" (a3), [a4] "=&v" (a4), [a5] "=&v" (a5),
                  [b0] "=&v" (b0), [b1] "=&v" (b1), [b2] "=&v" (b2),
                  [b3] "=&v" (b3), [b4] "=&v" (b4), [b5] "=&v" (b5),
                  [p0] "+r" (p0_iter), [p1] "+r" (p1_iter), [q] "+r" (q_iter), [cnt] "+r" (cnt)
                :
                : "zmm29", "zmm30", "zmm31", "cc", "memory"
            );

            __m512 vp_n2_0 = _mm512_loadu_ps(&p_n2[base_i0]);
            __m512 vp_n2_1 = _mm512_loadu_ps(&p_n2[base_i1]);

            #define TEST_Q2(R, ACC0, ACC1) do { \
                __m512 vn2s = _mm512_set1_ps(neg2s[R]); \
                __m512 vth  = _mm512_set1_ps(thresh_adj[R]); \
                __m512 vd0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ACC0), vn2s, vp_n2_0); \
                __m512 vd1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ACC1), vn2s, vp_n2_1); \
                __mmask16 m0 = _mm512_cmp_ps_mask(vd0, vth, _CMP_LE_OQ); \
                __mmask16 m1 = _mm512_cmp_ps_mask(vd1, vth, _CMP_LE_OQ); \
                uint32_t comb = ((uint32_t)m0) | (((uint32_t)m1) << 16); \
                if (__builtin_expect(comb != 0, 0)) { \
                    while (comb) { \
                        int b = __builtin_ctz(comb); \
                        comb &= comb - 1; \
                        int pid = base_i0 + b; \
                        if (pid < N) { \
                            float d2 = l2_sq_f32(qr[R], P_raw + (size_t)pid * D, D); \
                            insert_topk(d_out[R], i_out[R], k, d2, pid); \
                        } \
                    } \
                    thresh_adj[R] = d_out[R][k - 1] + q_const[R]; \
                } \
            } while (0)

            TEST_Q2(0, a0, b0); TEST_Q2(1, a1, b1); TEST_Q2(2, a2, b2);
            TEST_Q2(3, a3, b3); TEST_Q2(4, a4, b4); TEST_Q2(5, a5, b5);
            #undef TEST_Q2
        }

        // Handle odd trailing panel if any
        for (; p < N_panels; ++p) {
            const int base_i = p * 16;
            const uint32_t* __restrict pbase = panels + (size_t)p * panel_stride;
            __m512i a[6];
            for (int r = 0; r < 6; ++r) a[r] = _mm512_setzero_si512();
            for (int t = 0; t < K4; ++t) {
                __m512i vp = _mm512_load_si512(pbase + t * 16);
                const int32_t* qt = qb + t * 6;
                for (int r = 0; r < 6; ++r) a[r] = _mm512_dpbusd_epi32(a[r], vp, _mm512_set1_epi32(qt[r]));
            }
            __m512 vp_n2 = _mm512_loadu_ps(&p_n2[base_i]);
            for (int r = 0; r < 6; ++r) {
                __m512 vd = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a[r]), _mm512_set1_ps(neg2s[r]), vp_n2);
                __mmask16 msk = _mm512_cmp_ps_mask(vd, _mm512_set1_ps(thresh_adj[r]), _CMP_LE_OQ);
                if (__builtin_expect(msk != 0, 0)) {
                    uint32_t m32 = (uint32_t)msk;
                    while (m32) {
                        int b = __builtin_ctz(m32);
                        m32 &= m32 - 1;
                        int pid = base_i + b;
                        if (pid < N) {
                            float d2 = l2_sq_f32(qr[r], P_raw + (size_t)pid * D, D);
                            insert_topk(d_out[r], i_out[r], k, d2, pid);
                        }
                    }
                    thresh_adj[r] = d_out[r][k - 1] + q_const[r];
                }
            }
        }
    }

    // Tail queries (< 12)
    for (; j < M; ++j) {
        const int32_t* q0 = &Q_i32[(size_t)j * K4];
        float* dj = out_dist + (size_t)j * k;
        int64_t* ij = out_idx + (size_t)j * k;
        const float* qr = Q_raw + (size_t)j * D;
        float n2s = q_neg2s[j];
        float qc = q_margin_plus_bias[j] - q_n2[j];
        float tadj = dj[k - 1] + qc;

        for (int p = init_panels; p < N_panels; ++p) {
            const int base_i = p * 16;
            const uint32_t* __restrict pbase = panels + ((size_t)p * K4) * 16;
            __m512i a0 = _mm512_setzero_si512();
            for (int t = 0; t < K4; ++t) {
                __m512i vp = _mm512_load_si512(pbase + t * 16);
                a0 = _mm512_dpbusd_epi32(a0, vp, _mm512_set1_epi32(q0[t]));
            }
            __m512 vd = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), _mm512_set1_ps(n2s), _mm512_loadu_ps(&p_n2[base_i]));
            __mmask16 msk = _mm512_cmp_ps_mask(vd, _mm512_set1_ps(tadj), _CMP_LE_OQ);
            if (__builtin_expect(msk != 0, 0)) {
                uint32_t m32 = (uint32_t)msk;
                while (m32) {
                    int b = __builtin_ctz(m32);
                    m32 &= m32 - 1;
                    int pid = base_i + b;
                    if (pid < N) {
                        float d2 = l2_sq_f32(qr, P_raw + (size_t)pid * D, D);
                        insert_topk(dj, ij, k, d2, pid);
                    }
                }
                tadj = dj[k - 1] + qc;
            }
        }
    }
}

static void knn_vnni_exact(
    int N, int M, int D, int k,
    const float* __restrict P_raw, const float* __restrict Q_raw,
    int64_t* __restrict out_idx, float* __restrict out_dist
) {
    // 1. Single AVX-512 pass over P to compute coordinate min & max -> center mu = 0.5*(min+max) and global_p_max = 0.5*max(max-min)!
    // NOTE: Midrange centering is EVEN BETTER than mean centering for bounding max_abs AND takes only ONE pass instead of TWO!!
    std::vector<float> pmin(D), pmax(D);
    std::memcpy(pmin.data(), P_raw, sizeof(float) * D);
    std::memcpy(pmax.data(), P_raw, sizeof(float) * D);
    for (int i = 1; i < N; ++i) {
        const float* __restrict pi = P_raw + (size_t)i * D;
        int d = 0;
        for (; d + 16 <= D; d += 16) {
            __m512 v = _mm512_loadu_ps(pi + d);
            _mm512_storeu_ps(&pmin[d], _mm512_min_ps(_mm512_loadu_ps(&pmin[d]), v));
            _mm512_storeu_ps(&pmax[d], _mm512_max_ps(_mm512_loadu_ps(&pmax[d]), v));
        }
        for (; d < D; ++d) {
            if (pi[d] < pmin[d]) pmin[d] = pi[d];
            if (pi[d] > pmax[d]) pmax[d] = pi[d];
        }
    }

    const int K4 = (D + 3) / 4;
    const int D4 = K4 * 4;
    alignas(64) std::vector<float> mu(D4, 0.0f);
    float global_p_max = 0.0f;
    for (int d = 0; d < D; ++d) {
        mu[d] = 0.5f * (pmin[d] + pmax[d]);
        float half_span = 0.5f * (pmax[d] - pmin[d]);
        if (half_span > global_p_max) global_p_max = half_span;
    }

    const float S_p = (global_p_max > 0.0f) ? (global_p_max / 127.0f) : 1.0f;
    const float inv_Sp = 1.0f / S_p;

    const int N_panels = (N + 15) / 16;
    const int N_pad = N_panels * 16;
    uint32_t* panels = ensure_aligned(g_panels, g_panels_cap, (size_t)N_panels * K4 * 16);

    std::vector<float> p_n2(N_pad, 1e30f);
    float max_p_ep2 = 0.0f;
    float max_p_hat2 = 0.0f;

    // 2. Single AVX-512 vectorized pass over P: compute p_n2, quantize to uint8 (P_i8 + 127), compute err2 & hat2, pack into panels!
    const __m512 v_inv_Sp = _mm512_set1_ps(inv_Sp);
    const __m512 v_Sp     = _mm512_set1_ps(S_p);
    const __m512 v_m127   = _mm512_set1_ps(-127.0f);
    const __m512 v_p127   = _mm512_set1_ps(127.0f);
    const __m512i vi_127  = _mm512_set1_epi32(127);

    alignas(64) uint8_t tmp_p[4096];
    std::vector<uint8_t> tmp_p_dyn;
    uint8_t* tp = tmp_p;
    if (D4 > 4096) { tmp_p_dyn.resize(D4); tp = tmp_p_dyn.data(); }

    for (int i = 0; i < N; ++i) {
        const float* __restrict src = P_raw + (size_t)i * D;
        __m512 vn2 = _mm512_setzero_ps();
        __m512 verr2 = _mm512_setzero_ps();
        __m512 vhat2 = _mm512_setzero_ps();

        int d = 0;
        for (; d + 16 <= D; d += 16) {
            __m512 v = _mm512_sub_ps(_mm512_loadu_ps(src + d), _mm512_loadu_ps(&mu[d]));
            vn2 = _mm512_fmadd_ps(v, v, vn2);
            __m512 qf = _mm512_min_ps(v_p127, _mm512_max_ps(v_m127, _mm512_roundscale_ps(_mm512_mul_ps(v, v_inv_Sp), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
            __m512 hv = _mm512_mul_ps(qf, v_Sp);
            __m512 e = _mm512_sub_ps(v, hv);
            verr2 = _mm512_fmadd_ps(e, e, verr2);
            vhat2 = _mm512_fmadd_ps(hv, hv, vhat2);
            __m512i qi = _mm512_add_epi32(_mm512_cvtps_epi32(qf), vi_127);
            _mm_storeu_si128((__m128i*)(tp + d), _mm512_cvtepi32_epi8(qi));
        }
        float n2 = _mm512_reduce_add_ps(vn2);
        float err2 = _mm512_reduce_add_ps(verr2);
        float hat2 = _mm512_reduce_add_ps(vhat2);
        for (; d < D; ++d) {
            float v = src[d] - mu[d];
            n2 += v * v;
            float qf = std::nearbyintf(v * inv_Sp);
            if (qf > 127.0f) qf = 127.0f;
            else if (qf < -127.0f) qf = -127.0f;
            tp[d] = (uint8_t)((int)qf + 127);
            float hv = qf * S_p;
            float e = v - hv;
            err2 += e * e;
            hat2 += hv * hv;
        }
        for (int dd = D; dd < D4; ++dd) tp[dd] = 0;

        p_n2[i] = n2;
        if (err2 > max_p_ep2) max_p_ep2 = err2;
        if (hat2 > max_p_hat2) max_p_hat2 = hat2;

        int p = i >> 4;
        int lane = i & 15;
        uint32_t* pbase = panels + ((size_t)p * K4) * 16 + lane;
        const uint32_t* packed4 = reinterpret_cast<const uint32_t*>(tp);
        for (int t = 0; t < K4; ++t) pbase[t * 16] = packed4[t];
    }
    // Zero out unused lanes in the last partial panel
    if (N < N_pad) {
        int last_p = N_panels - 1;
        for (int lane = N & 15; lane < 16; ++lane) {
            uint32_t* pbase = panels + ((size_t)last_p * K4) * 16 + lane;
            for (int t = 0; t < K4; ++t) pbase[t * 16] = 0;
        }
    }

    const float max_p_ep = std::sqrt(max_p_ep2);
    const float max_p_hatn = std::sqrt(max_p_hat2);

    // 3. Quantize queries into SIGNED int8 (packed into int32_t groups of 4!)
    // Since P_u8 = P_i8 + 127 (for d < D, 0 for d >= D) and Q_i8 is signed int8 (0 for d >= D):
    //   dpbusd(P_u8, Q_i8) = dot(P_i8, Q_i8) + 127 * sum(Q_i8)
    // So:
    //   LB(q, p) = q_n2 + p_n2 - 2*sq*Sp*(dpbusd - 127*sum_q) - margin_q
    //            = p_n2 + (-2*sq*Sp)*dpbusd + (q_n2 + 2*sq*Sp*127*sum_q - margin_q)
    // Thus LB <= T  <=>  p_n2 + (-2*sq*Sp)*dpbusd <= T + (margin_q - 2*sq*Sp*127*sum_q) - q_n2 !!
    std::vector<int32_t> Q_i32((size_t)M * K4, 0);
    std::vector<float> q_n2(M), q_neg2s(M), q_margin_plus_bias(M);
    std::vector<int8_t> tmp_q(D4, 0);
    const float safety = 1.0002f;

    for (int j = 0; j < M; ++j) {
        const float* __restrict src = Q_raw + (size_t)j * D;
        float max_abs = 0.0f;
        float n2 = 0.0f;
        for (int d = 0; d < D; ++d) {
            float v = src[d] - mu[d];
            n2 += v * v;
            float av = std::abs(v);
            if (av > max_abs) max_abs = av;
        }
        q_n2[j] = n2;
        float qn = std::sqrt(n2);
        float sc = (max_abs > 0.0f) ? (max_abs / 127.0f) : 1.0f;
        float inv_sc = 1.0f / sc;
        float neg2s = -2.0f * sc * S_p;
        q_neg2s[j] = neg2s;

        int32_t sum_q = 0;
        float err2 = 0.0f;
        for (int d = 0; d < D; ++d) {
            float v = src[d] - mu[d];
            int qv = (int)std::lrintf(v * inv_sc);
            if (qv > 127) qv = 127;
            else if (qv < -127) qv = -127;
            tmp_q[d] = (int8_t)qv;
            sum_q += qv;
            float e = v - (float)qv * sc;
            err2 += e * e;
        }
        for (int d = D; d < D4; ++d) tmp_q[d] = 0;
        float eq = std::sqrt(err2);
        float margin = 2.0f * safety * (qn * max_p_ep + eq * max_p_hatn);
        // Fold -2*sq*Sp*127*sum_q directly into q_margin_plus_bias (note neg2s = -2*sq*Sp)!
        q_margin_plus_bias[j] = margin + neg2s * (float)(127 * sum_q);
        std::memcpy(&Q_i32[(size_t)j * K4], tmp_q.data(), sizeof(int32_t) * K4);
    }

    // 4. Pre-seed top-k with first init_panels * 16 points (128 points -> tight initial threshold)
    int init_panels = std::min(N_panels, std::max(1, (k + 127) / 16));
    int init_cnt = std::min(N, init_panels * 16);
    for (int j = 0; j < M; ++j) {
        float* dj = out_dist + (size_t)j * k;
        int64_t* ij = out_idx + (size_t)j * k;
        for (int t = 0; t < k; ++t) {
            dj[t] = std::numeric_limits<float>::infinity();
            ij[t] = -1;
        }
        const float* qvec = Q_raw + (size_t)j * D;
        for (int i = 0; i < init_cnt; ++i) {
            float d2 = l2_sq_f32(qvec, P_raw + (size_t)i * D, D);
            insert_topk(dj, ij, k, d2, i);
        }
    }

    if (init_panels >= N_panels) return;

    if (K4 == 25) {
        scan_panels_vnni<25>(N, M, D, k, K4, init_panels, N_panels,
            panels, Q_i32.data(), p_n2.data(),
            q_n2.data(), q_neg2s.data(), q_margin_plus_bias.data(),
            P_raw, Q_raw, out_idx, out_dist);
    } else {
        scan_panels_vnni<0>(N, M, D, k, K4, init_panels, N_panels,
            panels, Q_i32.data(), p_n2.data(),
            q_n2.data(), q_neg2s.data(), q_margin_plus_bias.data(),
            P_raw, Q_raw, out_idx, out_dist);
    }
}

static inline void f64_to_f32_avx512(const double* __restrict src, float* __restrict dst, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm512_cvtpd_ps(_mm512_loadu_pd(src + i)));
    }
    for (; i < n; ++i) dst[i] = (float)src[i];
}

static PyObject* knn_search(PyObject* self, PyObject* args) {
    PyObject *pts_obj, *q_obj;
    int k;
    if (!PyArg_ParseTuple(args, "OOi", &pts_obj, &q_obj, &k)) return nullptr;

    PyArrayObject *P_arr = nullptr, *Q_arr = nullptr;
    const float *P_ptr = nullptr, *Q_ptr = nullptr;
    int N = 0, D = 0, M = 0;

    if (PyArray_Check(pts_obj) && PyArray_IS_C_CONTIGUOUS((PyArrayObject*)pts_obj)) {
        PyArrayObject* pa = (PyArrayObject*)pts_obj;
        N = (int)PyArray_DIM(pa, 0);
        D = (int)PyArray_DIM(pa, 1);
        if (PyArray_TYPE(pa) == NPY_FLOAT) {
            P_ptr = (const float*)PyArray_DATA(pa);
        } else if (PyArray_TYPE(pa) == NPY_DOUBLE) {
            float* buf = ensure_aligned(g_Pf32, g_Pf32_cap, (size_t)N * D);
            f64_to_f32_avx512((const double*)PyArray_DATA(pa), buf, (size_t)N * D);
            P_ptr = buf;
        }
    }
    if (!P_ptr) {
        P_arr = (PyArrayObject*)PyArray_FROM_OTF(pts_obj, NPY_FLOAT, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_FORCECAST);
        if (!P_arr) return nullptr;
        N = (int)PyArray_DIM(P_arr, 0);
        D = (int)PyArray_DIM(P_arr, 1);
        P_ptr = (const float*)PyArray_DATA(P_arr);
    }

    if (PyArray_Check(q_obj) && PyArray_IS_C_CONTIGUOUS((PyArrayObject*)q_obj)) {
        PyArrayObject* qa = (PyArrayObject*)q_obj;
        M = (int)PyArray_DIM(qa, 0);
        if (PyArray_TYPE(qa) == NPY_FLOAT) {
            Q_ptr = (const float*)PyArray_DATA(qa);
        } else if (PyArray_TYPE(qa) == NPY_DOUBLE) {
            float* buf = ensure_aligned(g_Qf32, g_Qf32_cap, (size_t)M * D);
            f64_to_f32_avx512((const double*)PyArray_DATA(qa), buf, (size_t)M * D);
            Q_ptr = buf;
        }
    }
    if (!Q_ptr) {
        Q_arr = (PyArrayObject*)PyArray_FROM_OTF(q_obj, NPY_FLOAT, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_FORCECAST);
        if (!Q_arr) { Py_XDECREF(P_arr); return nullptr; }
        M = (int)PyArray_DIM(Q_arr, 0);
        Q_ptr = (const float*)PyArray_DATA(Q_arr);
    }

    if (k > N) k = N;

    npy_intp dims[2] = {M, k};
    PyArrayObject* idx_arr  = (PyArrayObject*)PyArray_SimpleNew(2, dims, NPY_INT64);
    PyArrayObject* dist_arr = (PyArrayObject*)PyArray_SimpleNew(2, dims, NPY_FLOAT);
    if (!idx_arr || !dist_arr) {
        Py_XDECREF(idx_arr); Py_XDECREF(dist_arr); Py_XDECREF(P_arr); Py_XDECREF(Q_arr);
        return nullptr;
    }

    if (M > 0 && k > 0 && N > 0) {
        knn_vnni_exact(N, M, D, k, P_ptr, Q_ptr,
                       (int64_t*)PyArray_DATA(idx_arr),
                       (float*)PyArray_DATA(dist_arr));
    }

    Py_XDECREF(P_arr);
    Py_XDECREF(Q_arr);

    PyObject* tup = PyTuple_New(2);
    PyTuple_SET_ITEM(tup, 0, (PyObject*)idx_arr);
    PyTuple_SET_ITEM(tup, 1, (PyObject*)dist_arr);
    return tup;
}

static PyMethodDef methods[] = {
    {"knn_search", knn_search, METH_VARARGS, "Broadcast-folded AVX-512 VNNI exact k-NN"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_kdtree_ext", nullptr, -1, methods
};

PyMODINIT_FUNC PyInit__kdtree_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
