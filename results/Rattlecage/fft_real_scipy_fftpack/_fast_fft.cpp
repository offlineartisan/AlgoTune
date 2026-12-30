#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <immintrin.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

static constexpr double PI = 3.141592653589793238462643383279502884;

struct SmallStageTw {
    int r;
    int stride;
    std::vector<float> fwd_re, fwd_im;
    std::vector<float> inv_re, inv_im;
};

struct RaderPlan {
    int p;
    int m;
    int g;
    std::vector<int> perm_in;
    std::vector<int> perm_out;
    std::vector<float> b_re;
    std::vector<float> b_im;
    std::vector<SmallStageTw> stages;
};

struct FFT1DPlan {
    int N;
    bool supported;
    std::vector<int> factors;
    std::vector<std::vector<float>> tw_re;
    std::vector<std::vector<float>> tw_im;
    std::unordered_map<int, RaderPlan> raders;
};

static int pow_mod(int a, int e, int m) {
    long long r = 1, b = a % m;
    while (e > 0) {
        if (e & 1) r = (r * b) % m;
        b = (b * b) % m;
        e >>= 1;
    }
    return (int)r;
}

static int find_primitive_root(int p) {
    int phi = p - 1;
    std::vector<int> pf;
    int t = phi;
    for (int d = 2; d * d <= t; ++d) {
        if (t % d == 0) {
            pf.push_back(d);
            while (t % d == 0) t /= d;
        }
    }
    if (t > 1) pf.push_back(t);
    for (int g = 2; g < p; ++g) {
        bool ok = true;
        for (int q : pf) {
            if (pow_mod(g, phi / q, p) == 1) { ok = false; break; }
        }
        if (ok) return g;
    }
    return 1;
}

static bool factor_smooth(int n, std::vector<int> &out) {
    while (n % 4 == 0) { out.push_back(4); n /= 4; }
    while (n % 2 == 0) { out.push_back(2); n /= 2; }
    while (n % 3 == 0) { out.push_back(3); n /= 3; }
    while (n % 5 == 0) { out.push_back(5); n /= 5; }
    while (n % 7 == 0) { out.push_back(7); n /= 7; }
    return n == 1;
}

static void scalar_dft(const std::vector<double> &in_re, const std::vector<double> &in_im,
                       std::vector<float> &out_re, std::vector<float> &out_im, int sign) {
    int m = (int)in_re.size();
    out_re.resize(m);
    out_im.resize(m);
    for (int k = 0; k < m; ++k) {
        double sr = 0.0, si = 0.0;
        for (int j = 0; j < m; ++j) {
            double ang = sign * 2.0 * PI * (double)((1LL * k * j) % m) / (double)m;
            double c = std::cos(ang), s = std::sin(ang);
            sr += in_re[j] * c - in_im[j] * s;
            si += in_re[j] * s + in_im[j] * c;
        }
        out_re[k] = (float)sr;
        out_im[k] = (float)si;
    }
}

static bool build_rader(int p, RaderPlan &rp) {
    rp.p = p;
    rp.m = p - 1;
    std::vector<int> sub_factors;
    if (!factor_smooth(rp.m, sub_factors)) return false;
    rp.g = find_primitive_root(p);
    int g_inv = pow_mod(rp.g, p - 2, p);
    rp.perm_in.resize(rp.m);
    rp.perm_out.resize(rp.m);
    int cur = 1, cur_inv = 1;
    for (int q = 0; q < rp.m; ++q) {
        rp.perm_in[q] = cur;
        rp.perm_out[q] = cur_inv;
        cur = (cur * rp.g) % p;
        cur_inv = (cur_inv * g_inv) % p;
    }
    std::vector<double> w_re(rp.m), w_im(rp.m);
    double inv_m = 1.0 / (double)rp.m;
    for (int q = 0; q < rp.m; ++q) {
        double ang = -2.0 * PI * (double)rp.perm_out[q] / (double)p;
        w_re[q] = std::cos(ang) * inv_m;
        w_im[q] = std::sin(ang) * inv_m;
    }
    scalar_dft(w_re, w_im, rp.b_re, rp.b_im, -1);

    int stride = 1;
    for (int r : sub_factors) {
        SmallStageTw st;
        st.r = r;
        st.stride = stride;
        st.fwd_re.resize((size_t)stride * r);
        st.fwd_im.resize((size_t)stride * r);
        st.inv_re.resize((size_t)stride * r);
        st.inv_im.resize((size_t)stride * r);
        int total = r * stride;
        for (int k = 0; k < stride; ++k) {
            for (int j = 0; j < r; ++j) {
                double ang = 2.0 * PI * (double)(j * k) / (double)total;
                float c = (float)std::cos(ang);
                float s = (float)std::sin(ang);
                st.fwd_re[k * r + j] = c;
                st.fwd_im[k * r + j] = -s;
                st.inv_re[k * r + j] = c;
                st.inv_im[k * r + j] = s;
            }
        }
        rp.stages.push_back(std::move(st));
        stride *= r;
    }
    return true;
}

static std::unordered_map<int, FFT1DPlan> g_plan_cache;

static const FFT1DPlan &get_plan(int N) {
    auto it = g_plan_cache.find(N);
    if (it != g_plan_cache.end()) return it->second;

    FFT1DPlan plan;
    plan.N = N;
    plan.supported = true;
    int rem = N;
    while (rem % 4 == 0) { plan.factors.push_back(4); rem /= 4; }
    while (rem % 2 == 0) { plan.factors.push_back(2); rem /= 2; }
    while (rem % 3 == 0) { plan.factors.push_back(3); rem /= 3; }
    while (rem % 5 == 0) { plan.factors.push_back(5); rem /= 5; }
    while (rem % 7 == 0) { plan.factors.push_back(7); rem /= 7; }
    for (int d = 11; d * d <= rem; d += 2) {
        while (rem % d == 0) {
            if (d > 127) { plan.supported = false; break; }
            if (plan.raders.find(d) == plan.raders.end()) {
                RaderPlan rp;
                if (!build_rader(d, rp)) { plan.supported = false; break; }
                plan.raders[d] = std::move(rp);
            }
            plan.factors.push_back(d);
            rem /= d;
        }
        if (!plan.supported) break;
    }
    if (plan.supported && rem > 1) {
        if (rem > 127) {
            plan.supported = false;
        } else {
            if (plan.raders.find(rem) == plan.raders.end()) {
                RaderPlan rp;
                if (!build_rader(rem, rp)) plan.supported = false;
                else plan.raders[rem] = std::move(rp);
            }
            if (plan.supported) plan.factors.push_back(rem);
        }
    }

    if (plan.supported) {
        int stride = 1;
        plan.tw_re.resize(plan.factors.size());
        plan.tw_im.resize(plan.factors.size());
        for (size_t s = 0; s < plan.factors.size(); ++s) {
            int r = plan.factors[s];
            int m = stride;
            int total = r * m;
            plan.tw_re[s].resize((size_t)r * m);
            plan.tw_im[s].resize((size_t)r * m);
            for (int k = 0; k < m; ++k) {
                for (int j = 0; j < r; ++j) {
                    double ang = -2.0 * PI * (double)(j * k) / (double)total;
                    plan.tw_re[s][k * r + j] = (float)std::cos(ang);
                    plan.tw_im[s][k * r + j] = (float)std::sin(ang);
                }
            }
            stride *= r;
        }
    }

    auto res = g_plan_cache.emplace(N, std::move(plan));
    return res.first->second;
}

static inline void cmul16(__m512 ar, __m512 ai, __m512 br, __m512 bi, __m512 &or_, __m512 &oi) {
    or_ = _mm512_fmsub_ps(ar, br, _mm512_mul_ps(ai, bi));
    oi  = _mm512_fmadd_ps(ar, bi, _mm512_mul_ps(ai, br));
}

// Fast 8x8 float AVX2 in-register transpose!
static inline void transpose8x8_ps(__m256 &r0, __m256 &r1, __m256 &r2, __m256 &r3,
                                   __m256 &r4, __m256 &r5, __m256 &r6, __m256 &r7) {
    __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1);
    __m256 t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3);
    __m256 t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5);
    __m256 t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);

    __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44), s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44), s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44), s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
    __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44), s7 = _mm256_shuffle_ps(t5, t7, 0xEE);

    r0 = _mm256_permute2f128_ps(s0, s4, 0x20); r1 = _mm256_permute2f128_ps(s1, s5, 0x20);
    r2 = _mm256_permute2f128_ps(s2, s6, 0x20); r3 = _mm256_permute2f128_ps(s3, s7, 0x20);
    r4 = _mm256_permute2f128_ps(s0, s4, 0x31); r5 = _mm256_permute2f128_ps(s1, s5, 0x31);
    r6 = _mm256_permute2f128_ps(s2, s6, 0x31); r7 = _mm256_permute2f128_ps(s3, s7, 0x31);
}

// Zero-memcpy smooth Stockham sub-FFT: swaps (sr,dr)/(si,di) and leaves result in (sr,si)!
template <int SIGN>
static inline void smooth_fft16_nomemcpy(float *&sr, float *&si, float *&dr, float *&di,
                                         int m, const std::vector<SmallStageTw> &stages) {
    const __m512 c3_r = _mm512_set1_ps(-0.5f);
    const __m512 c3_i = _mm512_set1_ps((float)SIGN * 0.86602540378443864676f);

    for (const auto &st : stages) {
        int r = st.r;
        int stride = st.stride;
        int q = m / (r * stride);
        const float *twr = (SIGN < 0) ? st.fwd_re.data() : st.inv_re.data();
        const float *twi = (SIGN < 0) ? st.fwd_im.data() : st.inv_im.data();

        if (r == 4) {
            for (int k = 0; k < stride; ++k) {
                __m512 w1r = _mm512_set1_ps(twr[k*4+1]), w1i = _mm512_set1_ps(twi[k*4+1]);
                __m512 w2r = _mm512_set1_ps(twr[k*4+2]), w2i = _mm512_set1_ps(twi[k*4+2]);
                __m512 w3r = _mm512_set1_ps(twr[k*4+3]), w3i = _mm512_set1_ps(twi[k*4+3]);
                for (int p = 0; p < q; ++p) {
                    int i0 = (p * stride + k) * 16;
                    int i1 = ((p + q) * stride + k) * 16;
                    int i2 = ((p + 2*q) * stride + k) * 16;
                    int i3 = ((p + 3*q) * stride + k) * 16;
                    __m512 a0r = _mm512_load_ps(sr+i0), a0i = _mm512_load_ps(si+i0);
                    __m512 t1r, t1i, t2r, t2i, t3r, t3i;
                    if (k == 0) {
                        t1r = _mm512_load_ps(sr+i1); t1i = _mm512_load_ps(si+i1);
                        t2r = _mm512_load_ps(sr+i2); t2i = _mm512_load_ps(si+i2);
                        t3r = _mm512_load_ps(sr+i3); t3i = _mm512_load_ps(si+i3);
                    } else {
                        cmul16(_mm512_load_ps(sr+i1), _mm512_load_ps(si+i1), w1r, w1i, t1r, t1i);
                        cmul16(_mm512_load_ps(sr+i2), _mm512_load_ps(si+i2), w2r, w2i, t2r, t2i);
                        cmul16(_mm512_load_ps(sr+i3), _mm512_load_ps(si+i3), w3r, w3i, t3r, t3i);
                    }
                    __m512 s0r = _mm512_add_ps(a0r, t2r), s0i = _mm512_add_ps(a0i, t2i);
                    __m512 d0r = _mm512_sub_ps(a0r, t2r), d0i = _mm512_sub_ps(a0i, t2i);
                    __m512 s1r = _mm512_add_ps(t1r, t3r), s1i = _mm512_add_ps(t1i, t3i);
                    __m512 d1r = _mm512_sub_ps(t1r, t3r), d1i = _mm512_sub_ps(t1i, t3i);
                    int o0 = (p * 4 * stride + k) * 16;
                    _mm512_store_ps(dr + o0,              _mm512_add_ps(s0r, s1r));
                    _mm512_store_ps(di + o0,              _mm512_add_ps(s0i, s1i));
                    _mm512_store_ps(dr + o0 + 2*stride*16,_mm512_sub_ps(s0r, s1r));
                    _mm512_store_ps(di + o0 + 2*stride*16,_mm512_sub_ps(s0i, s1i));
                    if constexpr (SIGN < 0) {
                        _mm512_store_ps(dr + o0 + stride*16,  _mm512_add_ps(d0r, d1i));
                        _mm512_store_ps(di + o0 + stride*16,  _mm512_sub_ps(d0i, d1r));
                        _mm512_store_ps(dr + o0 + 3*stride*16,_mm512_sub_ps(d0r, d1i));
                        _mm512_store_ps(di + o0 + 3*stride*16,_mm512_add_ps(d0i, d1r));
                    } else {
                        _mm512_store_ps(dr + o0 + stride*16,  _mm512_sub_ps(d0r, d1i));
                        _mm512_store_ps(di + o0 + stride*16,  _mm512_add_ps(d0i, d1r));
                        _mm512_store_ps(dr + o0 + 3*stride*16,_mm512_add_ps(d0r, d1i));
                        _mm512_store_ps(di + o0 + 3*stride*16,_mm512_sub_ps(d0i, d1r));
                    }
                }
            }
        } else if (r == 3) {
            for (int k = 0; k < stride; ++k) {
                __m512 w1r = _mm512_set1_ps(twr[k*3+1]), w1i = _mm512_set1_ps(twi[k*3+1]);
                __m512 w2r = _mm512_set1_ps(twr[k*3+2]), w2i = _mm512_set1_ps(twi[k*3+2]);
                for (int p = 0; p < q; ++p) {
                    int i0 = (p * stride + k) * 16;
                    int i1 = ((p + q) * stride + k) * 16;
                    int i2 = ((p + 2*q) * stride + k) * 16;
                    __m512 a0r = _mm512_load_ps(sr+i0), a0i = _mm512_load_ps(si+i0);
                    __m512 t1r, t1i, t2r, t2i;
                    if (k == 0) {
                        t1r = _mm512_load_ps(sr+i1); t1i = _mm512_load_ps(si+i1);
                        t2r = _mm512_load_ps(sr+i2); t2i = _mm512_load_ps(si+i2);
                    } else {
                        cmul16(_mm512_load_ps(sr+i1), _mm512_load_ps(si+i1), w1r, w1i, t1r, t1i);
                        cmul16(_mm512_load_ps(sr+i2), _mm512_load_ps(si+i2), w2r, w2i, t2r, t2i);
                    }
                    __m512 sumr = _mm512_add_ps(t1r, t2r), sumi = _mm512_add_ps(t1i, t2i);
                    __m512 difr = _mm512_sub_ps(t1r, t2r), difi = _mm512_sub_ps(t1i, t2i);
                    __m512 mr = _mm512_fmadd_ps(c3_r, sumr, a0r), mi = _mm512_fmadd_ps(c3_r, sumi, a0i);
                    __m512 nr = _mm512_mul_ps(c3_i, difi), ni = _mm512_mul_ps(c3_i, difr);
                    int o0 = (p * 3 * stride + k) * 16;
                    _mm512_store_ps(dr + o0,             _mm512_add_ps(a0r, sumr));
                    _mm512_store_ps(di + o0,             _mm512_add_ps(a0i, sumi));
                    _mm512_store_ps(dr + o0 + stride*16, _mm512_sub_ps(mr, nr));
                    _mm512_store_ps(di + o0 + stride*16, _mm512_add_ps(mi, ni));
                    _mm512_store_ps(dr + o0 + 2*stride*16,_mm512_add_ps(mr, nr));
                    _mm512_store_ps(di + o0 + 2*stride*16,_mm512_sub_ps(mi, ni));
                }
            }
        } else if (r == 2) {
            for (int k = 0; k < stride; ++k) {
                __m512 wr = _mm512_set1_ps(twr[k*2+1]), wi = _mm512_set1_ps(twi[k*2+1]);
                for (int p = 0; p < q; ++p) {
                    int i0 = (p * stride + k) * 16;
                    int i1 = ((p + q) * stride + k) * 16;
                    __m512 a0r = _mm512_load_ps(sr+i0), a0i = _mm512_load_ps(si+i0);
                    __m512 t1r, t1i;
                    if (k == 0) { t1r = _mm512_load_ps(sr+i1); t1i = _mm512_load_ps(si+i1); }
                    else cmul16(_mm512_load_ps(sr+i1), _mm512_load_ps(si+i1), wr, wi, t1r, t1i);
                    int o0 = (p * 2 * stride + k) * 16;
                    _mm512_store_ps(dr + o0,             _mm512_add_ps(a0r, t1r));
                    _mm512_store_ps(di + o0,             _mm512_add_ps(a0i, t1i));
                    _mm512_store_ps(dr + o0 + stride*16, _mm512_sub_ps(a0r, t1r));
                    _mm512_store_ps(di + o0 + stride*16, _mm512_sub_ps(a0i, t1i));
                }
            }
        } else {
            float cr[7][7], ci[7][7];
            for (int u = 0; u < r; ++u) for (int v = 0; v < r; ++v) {
                double ang = SIGN * 2.0 * PI * (double)(u * v) / (double)r;
                cr[u][v] = (float)std::cos(ang); ci[u][v] = (float)std::sin(ang);
            }
            for (int k = 0; k < stride; ++k) {
                __m512 wr[7], wi[7];
                for (int j = 1; j < r; ++j) { wr[j] = _mm512_set1_ps(twr[k*r+j]); wi[j] = _mm512_set1_ps(twi[k*r+j]); }
                for (int p = 0; p < q; ++p) {
                    __m512 tr[7], ti[7];
                    int i0 = (p * stride + k) * 16;
                    tr[0] = _mm512_load_ps(sr+i0); ti[0] = _mm512_load_ps(si+i0);
                    for (int j = 1; j < r; ++j) {
                        int idx = ((p + j*q)*stride + k)*16;
                        if (k == 0) { tr[j] = _mm512_load_ps(sr+idx); ti[j] = _mm512_load_ps(si+idx); }
                        else cmul16(_mm512_load_ps(sr+idx), _mm512_load_ps(si+idx), wr[j], wi[j], tr[j], ti[j]);
                    }
                    int o0 = (p * r * stride + k) * 16;
                    for (int u = 0; u < r; ++u) {
                        __m512 outr = tr[0], outi = ti[0];
                        for (int j = 1; j < r; ++j) {
                            __m512 pr, pi;
                            cmul16(tr[j], ti[j], _mm512_set1_ps(cr[u][j]), _mm512_set1_ps(ci[u][j]), pr, pi);
                            outr = _mm512_add_ps(outr, pr); outi = _mm512_add_ps(outi, pi);
                        }
                        _mm512_store_ps(dr + o0 + u*stride*16, outr);
                        _mm512_store_ps(di + o0 + u*stride*16, outi);
                    }
                }
            }
        }
        std::swap(sr, dr);
        std::swap(si, di);
    }
}

// Forward 16-wide Stockham FFT; returns pointer pair (out_re, out_im) with ZERO final memcpy!
static std::pair<float*, float*> fft16_forward_nomemcpy(const FFT1DPlan &plan,
                                                        float *re, float *im,
                                                        float *tre, float *tim,
                                                        float *rader_buf) {
    int N = plan.N;
    if (N <= 1) return {re, im};
    float *sr = re, *si = im, *dr = tre, *di = tim;
    int stride = 1;

    for (size_t s = 0; s < plan.factors.size(); ++s) {
        int r = plan.factors[s];
        int q = N / (r * stride);
        const float *twr = plan.tw_re[s].data();
        const float *twi = plan.tw_im[s].data();

        if (r == 2) {
            for (int k = 0; k < stride; ++k) {
                __m512 w1r = _mm512_set1_ps(twr[k * 2 + 1]);
                __m512 w1i = _mm512_set1_ps(twi[k * 2 + 1]);
                for (int p = 0; p < q; ++p) {
                    int i0 = (p * stride + k) * 16;
                    int i1 = ((p + q) * stride + k) * 16;
                    __m512 a0r = _mm512_load_ps(sr + i0), a0i = _mm512_load_ps(si + i0);
                    __m512 t1r, t1i;
                    if (k == 0) { t1r = _mm512_load_ps(sr + i1); t1i = _mm512_load_ps(si + i1); }
                    else cmul16(_mm512_load_ps(sr + i1), _mm512_load_ps(si + i1), w1r, w1i, t1r, t1i);
                    int o0 = (p * 2 * stride + k) * 16;
                    int o1 = o0 + stride * 16;
                    _mm512_store_ps(dr + o0, _mm512_add_ps(a0r, t1r));
                    _mm512_store_ps(di + o0, _mm512_add_ps(a0i, t1i));
                    _mm512_store_ps(dr + o1, _mm512_sub_ps(a0r, t1r));
                    _mm512_store_ps(di + o1, _mm512_sub_ps(a0i, t1i));
                }
            }
        } else if (r == 4) {
            for (int k = 0; k < stride; ++k) {
                __m512 w1r = _mm512_set1_ps(twr[k*4+1]), w1i = _mm512_set1_ps(twi[k*4+1]);
                __m512 w2r = _mm512_set1_ps(twr[k*4+2]), w2i = _mm512_set1_ps(twi[k*4+2]);
                __m512 w3r = _mm512_set1_ps(twr[k*4+3]), w3i = _mm512_set1_ps(twi[k*4+3]);
                for (int p = 0; p < q; ++p) {
                    int i0 = (p * stride + k) * 16;
                    int i1 = ((p + q) * stride + k) * 16;
                    int i2 = ((p + 2*q) * stride + k) * 16;
                    int i3 = ((p + 3*q) * stride + k) * 16;
                    __m512 a0r = _mm512_load_ps(sr+i0), a0i = _mm512_load_ps(si+i0);
                    __m512 t1r, t1i, t2r, t2i, t3r, t3i;
                    cmul16(_mm512_load_ps(sr+i1), _mm512_load_ps(si+i1), w1r, w1i, t1r, t1i);
                    cmul16(_mm512_load_ps(sr+i2), _mm512_load_ps(si+i2), w2r, w2i, t2r, t2i);
                    cmul16(_mm512_load_ps(sr+i3), _mm512_load_ps(si+i3), w3r, w3i, t3r, t3i);
                    __m512 s0r = _mm512_add_ps(a0r, t2r), s0i = _mm512_add_ps(a0i, t2i);
                    __m512 d0r = _mm512_sub_ps(a0r, t2r), d0i = _mm512_sub_ps(a0i, t2i);
                    __m512 s1r = _mm512_add_ps(t1r, t3r), s1i = _mm512_add_ps(t1i, t3i);
                    __m512 d1r = _mm512_sub_ps(t1r, t3r), d1i = _mm512_sub_ps(t1i, t3i);
                    int o0 = (p * 4 * stride + k) * 16;
                    _mm512_store_ps(dr + o0,               _mm512_add_ps(s0r, s1r));
                    _mm512_store_ps(di + o0,               _mm512_add_ps(s0i, s1i));
                    _mm512_store_ps(dr + o0 + stride*16,   _mm512_add_ps(d0r, d1i));
                    _mm512_store_ps(di + o0 + stride*16,   _mm512_sub_ps(d0i, d1r));
                    _mm512_store_ps(dr + o0 + 2*stride*16, _mm512_sub_ps(s0r, s1r));
                    _mm512_store_ps(di + o0 + 2*stride*16, _mm512_sub_ps(s0i, s1i));
                    _mm512_store_ps(dr + o0 + 3*stride*16, _mm512_sub_ps(d0r, d1i));
                    _mm512_store_ps(di + o0 + 3*stride*16, _mm512_add_ps(d0i, d1r));
                }
            }
        } else if (r == 3) {
            const __m512 c1 = _mm512_set1_ps(-0.5f);
            const __m512 s1 = _mm512_set1_ps(-0.86602540378443864676f);
            for (int k = 0; k < stride; ++k) {
                __m512 w1r = _mm512_set1_ps(twr[k*3+1]), w1i = _mm512_set1_ps(twi[k*3+1]);
                __m512 w2r = _mm512_set1_ps(twr[k*3+2]), w2i = _mm512_set1_ps(twi[k*3+2]);
                for (int p = 0; p < q; ++p) {
                    int i0 = (p * stride + k) * 16;
                    int i1 = ((p + q) * stride + k) * 16;
                    int i2 = ((p + 2*q) * stride + k) * 16;
                    __m512 a0r = _mm512_load_ps(sr+i0), a0i = _mm512_load_ps(si+i0);
                    __m512 t1r, t1i, t2r, t2i;
                    cmul16(_mm512_load_ps(sr+i1), _mm512_load_ps(si+i1), w1r, w1i, t1r, t1i);
                    cmul16(_mm512_load_ps(sr+i2), _mm512_load_ps(si+i2), w2r, w2i, t2r, t2i);
                    __m512 sumr = _mm512_add_ps(t1r, t2r), sumi = _mm512_add_ps(t1i, t2i);
                    __m512 difr = _mm512_sub_ps(t1r, t2r), difi = _mm512_sub_ps(t1i, t2i);
                    __m512 mr = _mm512_fmadd_ps(c1, sumr, a0r), mi = _mm512_fmadd_ps(c1, sumi, a0i);
                    __m512 nr = _mm512_mul_ps(s1, difi), ni = _mm512_mul_ps(s1, difr);
                    int o0 = (p * 3 * stride + k) * 16;
                    _mm512_store_ps(dr + o0,              _mm512_add_ps(a0r, sumr));
                    _mm512_store_ps(di + o0,              _mm512_add_ps(a0i, sumi));
                    _mm512_store_ps(dr + o0 + stride*16,  _mm512_sub_ps(mr, nr));
                    _mm512_store_ps(di + o0 + stride*16,  _mm512_add_ps(mi, ni));
                    _mm512_store_ps(dr + o0 + 2*stride*16,_mm512_add_ps(mr, nr));
                    _mm512_store_ps(di + o0 + 2*stride*16,_mm512_sub_ps(mi, ni));
                }
            }
        } else if (r == 5 || r == 7) {
            float cr[7][7], ci[7][7];
            for (int u = 0; u < r; ++u)
                for (int v = 0; v < r; ++v) {
                    double ang = -2.0 * PI * (double)(u * v) / (double)r;
                    cr[u][v] = (float)std::cos(ang); ci[u][v] = (float)std::sin(ang);
                }
            for (int k = 0; k < stride; ++k) {
                __m512 wr[7], wi[7];
                for (int j = 1; j < r; ++j) { wr[j] = _mm512_set1_ps(twr[k*r+j]); wi[j] = _mm512_set1_ps(twi[k*r+j]); }
                for (int p = 0; p < q; ++p) {
                    __m512 tr[7], ti[7];
                    int i0 = (p * stride + k) * 16;
                    tr[0] = _mm512_load_ps(sr+i0); ti[0] = _mm512_load_ps(si+i0);
                    for (int j = 1; j < r; ++j) {
                        int idx = ((p + j*q)*stride + k)*16;
                        cmul16(_mm512_load_ps(sr+idx), _mm512_load_ps(si+idx), wr[j], wi[j], tr[j], ti[j]);
                    }
                    int o0 = (p * r * stride + k) * 16;
                    for (int u = 0; u < r; ++u) {
                        __m512 outr = tr[0], outi = ti[0];
                        for (int j = 1; j < r; ++j) {
                            __m512 pr, pi;
                            cmul16(tr[j], ti[j], _mm512_set1_ps(cr[u][j]), _mm512_set1_ps(ci[u][j]), pr, pi);
                            outr = _mm512_add_ps(outr, pr); outi = _mm512_add_ps(outi, pi);
                        }
                        _mm512_store_ps(dr + o0 + u*stride*16, outr);
                        _mm512_store_ps(di + o0 + u*stride*16, outi);
                    }
                }
            }
        } else {
            const RaderPlan &rp = plan.raders.at(r);
            int m = rp.m;
            float *a_re0 = rader_buf;
            float *a_im0 = a_re0 + m * 16;
            float *t_re0 = a_im0 + m * 16;
            float *t_im0 = t_re0 + m * 16;
            const int *pin = rp.perm_in.data();
            const int *pout = rp.perm_out.data();
            const float *bre = rp.b_re.data();
            const float *bim = rp.b_im.data();

            for (int k = 0; k < stride; ++k) {
                const float *twr_k = twr + k * r;
                const float *twi_k = twi + k * r;
                for (int p = 0; p < q; ++p) {
                    int i0 = (p * stride + k) * 16;
                    __m512 x0r = _mm512_load_ps(sr + i0);
                    __m512 x0i = _mm512_load_ps(si + i0);
                    __m512 sumr = x0r, sumi = x0i;

                    float *ar = a_re0, *ai = a_im0, *tr_b = t_re0, *ti_b = t_im0;

                    if (k == 0) {
                        for (int qi = 0; qi < m; ++qi) {
                            int j = pin[qi];
                            int idx = ((p + j * q) * stride) * 16;
                            __m512 xr = _mm512_load_ps(sr + idx);
                            __m512 xi = _mm512_load_ps(si + idx);
                            sumr = _mm512_add_ps(sumr, xr);
                            sumi = _mm512_add_ps(sumi, xi);
                            _mm512_store_ps(ar + qi * 16, xr);
                            _mm512_store_ps(ai + qi * 16, xi);
                        }
                    } else {
                        for (int qi = 0; qi < m; ++qi) {
                            int j = pin[qi];
                            int idx = ((p + j * q) * stride + k) * 16;
                            __m512 xr, xi;
                            cmul16(_mm512_load_ps(sr + idx), _mm512_load_ps(si + idx),
                                   _mm512_set1_ps(twr_k[j]), _mm512_set1_ps(twi_k[j]), xr, xi);
                            sumr = _mm512_add_ps(sumr, xr);
                            sumi = _mm512_add_ps(sumi, xi);
                            _mm512_store_ps(ar + qi * 16, xr);
                            _mm512_store_ps(ai + qi * 16, xi);
                        }
                    }

                    int o0 = (p * r * stride + k) * 16;
                    _mm512_store_ps(dr + o0, sumr);
                    _mm512_store_ps(di + o0, sumi);

                    // ZERO memcpy! Result ends in (ar, ai)
                    smooth_fft16_nomemcpy<-1>(ar, ai, tr_b, ti_b, m, rp.stages);

                    for (int qi = 0; qi < m; ++qi) {
                        __m512 pr, pi;
                        cmul16(_mm512_load_ps(ar + qi * 16), _mm512_load_ps(ai + qi * 16),
                               _mm512_set1_ps(bre[qi]), _mm512_set1_ps(bim[qi]), pr, pi);
                        _mm512_store_ps(ar + qi * 16, pr);
                        _mm512_store_ps(ai + qi * 16, pi);
                    }

                    smooth_fft16_nomemcpy<+1>(ar, ai, tr_b, ti_b, m, rp.stages);

                    for (int qi = 0; qi < m; ++qi) {
                        int u = pout[qi];
                        _mm512_store_ps(dr + o0 + u * stride * 16, _mm512_add_ps(x0r, _mm512_load_ps(ar + qi * 16)));
                        _mm512_store_ps(di + o0 + u * stride * 16, _mm512_add_ps(x0i, _mm512_load_ps(ai + qi * 16)));
                    }
                }
            }
        }

        stride *= r;
        std::swap(sr, dr);
        std::swap(si, di);
    }

    return {sr, si};
}

// Persistent aligned workspace (zero malloc/page-fault overhead across calls!)
struct Workspace {
    float *mid_re = nullptr, *mid_im = nullptr;
    size_t mid_cap = 0;
    float *buf_re = nullptr, *buf_im = nullptr, *tmp_re = nullptr, *tmp_im = nullptr;
    size_t buf_cap = 0;
    float *rader_buf = nullptr;

    void ensure(size_t mid_floats, size_t buf_floats) {
        if (mid_floats > mid_cap) {
            std::free(mid_re); std::free(mid_im);
            size_t bytes = ((mid_floats * sizeof(float)) + 63) & ~63ULL;
            mid_re = (float *)std::aligned_alloc(64, bytes);
            mid_im = (float *)std::aligned_alloc(64, bytes);
            mid_cap = mid_floats;
        }
        if (buf_floats > buf_cap) {
            std::free(buf_re); std::free(buf_im); std::free(tmp_re); std::free(tmp_im);
            size_t bytes = ((buf_floats * sizeof(float)) + 63) & ~63ULL;
            buf_re = (float *)std::aligned_alloc(64, bytes);
            buf_im = (float *)std::aligned_alloc(64, bytes);
            tmp_re = (float *)std::aligned_alloc(64, bytes);
            tmp_im = (float *)std::aligned_alloc(64, bytes);
            buf_cap = buf_floats;
        }
        if (!rader_buf) {
            rader_buf = (float *)std::aligned_alloc(64, 128 * 16 * 4 * sizeof(float));
        }
    }
};
static Workspace g_ws;

static PyObject *fast_rfft2_full(PyObject *self, PyObject *args) {
    PyObject *x_obj;
    if (!PyArg_ParseTuple(args, "O", &x_obj)) return NULL;

    PyArrayObject *x_arr = (PyArrayObject *)PyArray_FROM_OTF(
        x_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!x_arr) return NULL;
    if (PyArray_NDIM(x_arr) != 2) { Py_DECREF(x_arr); Py_RETURN_NONE; }

    int H = (int)PyArray_DIM(x_arr, 0);
    int W = (int)PyArray_DIM(x_arr, 1);
    if (H < 16 || W < 16 || (W & 1) != 0) { Py_DECREF(x_arr); Py_RETURN_NONE; }

    int M = W / 2;
    const FFT1DPlan &plan_row = get_plan(M);
    const FFT1DPlan &plan_col = get_plan(H);
    if (!plan_row.supported || !plan_col.supported) { Py_DECREF(x_arr); Py_RETURN_NONE; }

    int W_half = M + 1;
    int n_strips = (W_half + 15) / 16;
    int max_len = (M > H) ? M : H;

    // Column-strip-contiguous layout for mid_re/mid_im: [strip][r][0..15]!
    // Eliminates Pass 2 load copy completely (0.00 ms load2!)
    g_ws.ensure((size_t)n_strips * (size_t)H * 16, (size_t)(max_len + 1) * 16);

    npy_intp out_dims[2] = {H, W};
    PyArrayObject *out_arr = (PyArrayObject *)PyArray_SimpleNew(2, out_dims, NPY_COMPLEX64);
    if (!out_arr) { Py_DECREF(x_arr); return NULL; }

    const double *X = (const double *)PyArray_DATA(x_arr);
    float *OUT = (float *)PyArray_DATA(out_arr);

    float *mid_re = g_ws.mid_re, *mid_im = g_ws.mid_im;
    float *buf_re = g_ws.buf_re, *buf_im = g_ws.buf_im;
    float *tmp_re = g_ws.tmp_re, *tmp_im = g_ws.tmp_im;
    float *rader_buf = g_ws.rader_buf;

    static std::unordered_map<int, std::pair<std::vector<float>, std::vector<float>>> rtw_cache;
    auto it_rtw = rtw_cache.find(W);
    if (it_rtw == rtw_cache.end()) {
        std::vector<float> rc(M), rs(M);
        for (int k = 0; k < M; ++k) {
            double ang = -2.0 * PI * (double)k / (double)W;
            rc[k] = (float)std::cos(ang);
            rs[k] = (float)std::sin(ang);
        }
        it_rtw = rtw_cache.emplace(W, std::make_pair(std::move(rc), std::move(rs))).first;
    }
    const float *rtw_c = it_rtw->second.first.data();
    const float *rtw_s = it_rtw->second.second.data();

    const __m512 vhalf = _mm512_set1_ps(0.5f);
    const __m512i idx_ev = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i idx_od = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);

    // PASS 1: 16 rows at a time -> AVX-512 f64->f32 + 8x8 register transpose -> FFT -> R2C unpack -> AVX2 8x8 transpose into column-strip mid!
    for (int r0 = 0; r0 < H; r0 += 16) {
        int rcnt = (r0 + 16 <= H) ? 16 : (H - r0);

        if (rcnt == 16) {
            int k0 = 0;
            for (; k0 + 8 <= M; k0 += 8) {
                // Load 8 rows (half=0: lanes 0..7, half=1: lanes 8..15), convert 16 doubles -> 8 evens + 8 odds, transpose 8x8!
                for (int half = 0; half < 2; ++half) {
                    __m256 er[8], or_[8];
                    for (int l = 0; l < 8; ++l) {
                        const double *row = X + (size_t)(r0 + half * 8 + l) * W + 2 * k0;
                        __m256 f0 = _mm512_cvtpd_ps(_mm512_loadu_pd(row));
                        __m256 f1 = _mm512_cvtpd_ps(_mm512_loadu_pd(row + 8));
                        __m512 f01 = _mm512_insertf32x8(_mm512_castps256_ps512(f0), f1, 1);
                        er[l]  = _mm512_castps512_ps256(_mm512_permutexvar_ps(idx_ev, f01));
                        or_[l] = _mm512_castps512_ps256(_mm512_permutexvar_ps(idx_od, f01));
                    }
                    transpose8x8_ps(er[0], er[1], er[2], er[3], er[4], er[5], er[6], er[7]);
                    transpose8x8_ps(or_[0], or_[1], or_[2], or_[3], or_[4], or_[5], or_[6], or_[7]);
                    for (int j = 0; j < 8; ++j) {
                        _mm256_store_ps(buf_re + (k0 + j) * 16 + half * 8, er[j]);
                        _mm256_store_ps(buf_im + (k0 + j) * 16 + half * 8, or_[j]);
                    }
                }
            }
            for (; k0 < M; ++k0) {
                for (int lane = 0; lane < 16; ++lane) {
                    const double *row = X + (size_t)(r0 + lane) * W;
                    buf_re[k0 * 16 + lane] = (float)row[2 * k0];
                    buf_im[k0 * 16 + lane] = (float)row[2 * k0 + 1];
                }
            }
        } else {
            for (int k = 0; k < M; ++k) {
                for (int lane = 0; lane < rcnt; ++lane) {
                    const double *row = X + (size_t)(r0 + lane) * W;
                    buf_re[k * 16 + lane] = (float)row[2 * k];
                    buf_im[k * 16 + lane] = (float)row[2 * k + 1];
                }
                for (int lane = rcnt; lane < 16; ++lane) {
                    buf_re[k * 16 + lane] = 0.0f;
                    buf_im[k * 16 + lane] = 0.0f;
                }
            }
        }

        auto [fr, fi] = fft16_forward_nomemcpy(plan_row, buf_re, buf_im, tmp_re, tmp_im, rader_buf);
        // Pick the other buffer for unpacked spectrum [0..M] x 16
        float *ur = (fr == buf_re) ? tmp_re : buf_re;
        float *ui = (fi == buf_im) ? tmp_im : buf_im;

        // Unpack R2C: k = 0 and k = M
        {
            __m512 z0r = _mm512_load_ps(fr);
            __m512 z0i = _mm512_load_ps(fi);
            _mm512_store_ps(ur, _mm512_add_ps(z0r, z0i));
            _mm512_store_ps(ui, _mm512_setzero_ps());
            _mm512_store_ps(ur + M * 16, _mm512_sub_ps(z0r, z0i));
            _mm512_store_ps(ui + M * 16, _mm512_setzero_ps());
        }

        int khalf = M / 2;
        for (int k = 1; k <= khalf; ++k) {
            int mk = M - k;
            __m512 zkr  = _mm512_load_ps(fr + k * 16);
            __m512 zki  = _mm512_load_ps(fi + k * 16);
            __m512 zmkr = _mm512_load_ps(fr + mk * 16);
            __m512 zmki = _mm512_load_ps(fi + mk * 16);

            __m512 er  = _mm512_mul_ps(vhalf, _mm512_add_ps(zkr, zmkr));
            __m512 ei  = _mm512_mul_ps(vhalf, _mm512_sub_ps(zki, zmki));
            __m512 or_ = _mm512_mul_ps(vhalf, _mm512_add_ps(zki, zmki));
            __m512 oi  = _mm512_mul_ps(vhalf, _mm512_sub_ps(zmkr, zkr));

            __m512 tr, ti;
            cmul16(or_, oi, _mm512_set1_ps(rtw_c[k]), _mm512_set1_ps(rtw_s[k]), tr, ti);

            _mm512_store_ps(ur + k * 16,  _mm512_add_ps(er, tr));
            _mm512_store_ps(ui + k * 16,  _mm512_add_ps(ei, ti));
            _mm512_store_ps(ur + mk * 16, _mm512_sub_ps(er, tr));
            _mm512_store_ps(ui + mk * 16, _mm512_sub_ps(ti, ei));
        }

        // Transpose ur/ui [0..W_half-1][0..15] into column-strip layout mid_re[strip * H * 16 + r * 16 + col]!
        for (int strip = 0; strip < n_strips; ++strip) {
            int c0 = strip * 16;
            int ccnt = (c0 + 16 <= W_half) ? 16 : (W_half - c0);
            float *dst_re = mid_re + ((size_t)strip * H + r0) * 16;
            float *dst_im = mid_im + ((size_t)strip * H + r0) * 16;

            if (ccnt == 16 && rcnt == 16) {
                // 16x16 transpose via four 8x8 AVX2 in-register transposes!
                for (int bh = 0; bh < 2; ++bh) {       // rows r0 + bh*8 .. +7
                    for (int bw = 0; bw < 2; ++bw) {   // cols c0 + bw*8 .. +7
                        __m256 rr[8], ii[8];
                        for (int j = 0; j < 8; ++j) {
                            rr[j] = _mm256_load_ps(ur + (c0 + bw * 8 + j) * 16 + bh * 8);
                            ii[j] = _mm256_load_ps(ui + (c0 + bw * 8 + j) * 16 + bh * 8);
                        }
                        transpose8x8_ps(rr[0], rr[1], rr[2], rr[3], rr[4], rr[5], rr[6], rr[7]);
                        transpose8x8_ps(ii[0], ii[1], ii[2], ii[3], ii[4], ii[5], ii[6], ii[7]);
                        for (int l = 0; l < 8; ++l) {
                            _mm256_store_ps(dst_re + (bh * 8 + l) * 16 + bw * 8, rr[l]);
                            _mm256_store_ps(dst_im + (bh * 8 + l) * 16 + bw * 8, ii[l]);
                        }
                    }
                }
            } else {
                for (int l = 0; l < rcnt; ++l) {
                    for (int c = 0; c < ccnt; ++c) {
                        dst_re[l * 16 + c] = ur[(c0 + c) * 16 + l];
                        dst_im[l * 16 + c] = ui[(c0 + c) * 16 + l];
                    }
                    for (int c = ccnt; c < 16; ++c) {
                        dst_re[l * 16 + c] = 0.0f;
                        dst_im[l * 16 + c] = 0.0f;
                    }
                }
            }
        }
    }

    Py_DECREF(x_arr);

    // PASS 2: ZERO LOAD COPY!! mid_re/mid_im strip is ALREADY contiguous (H x 16) aligned to 64 bytes!
    const __m512i idx_lo = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    const __m512i idx_hi = _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
    const __m512i rev_lo = _mm512_setr_epi32(15, 31, 14, 30, 13, 29, 12, 28, 11, 27, 10, 26, 9, 25, 8, 24);
    const __m512i rev_hi = _mm512_setr_epi32(7, 23, 6, 22, 5, 21, 4, 20, 3, 19, 2, 18, 1, 17, 0, 16);
    const __m512 vneg = _mm512_set1_ps(-0.0f);

    for (int strip = 0; strip < n_strips; ++strip) {
        int c0 = strip * 16;
        int ccnt = (c0 + 16 <= W_half) ? 16 : (W_half - c0);
        float *s_re = mid_re + (size_t)strip * H * 16;
        float *s_im = mid_im + (size_t)strip * H * 16;

        auto [or_, oi] = fft16_forward_nomemcpy(plan_col, s_re, s_im, tmp_re, tmp_im, rader_buf);

        if (ccnt == 16 && c0 >= 1 && c0 + 16 <= M) {
            int mir_c = W - c0 - 15;
            for (int r = 0; r < H; ++r) {
                __m512 vr = _mm512_load_ps(or_ + r * 16);
                __m512 vi = _mm512_load_ps(oi + r * 16);
                float *dst = OUT + ((size_t)r * W + c0) * 2;
                _mm512_storeu_ps(dst,      _mm512_permutex2var_ps(vr, idx_lo, vi));
                _mm512_storeu_ps(dst + 16, _mm512_permutex2var_ps(vr, idx_hi, vi));

                int mr = (r == 0) ? 0 : (H - r);
                __m512 nvi = _mm512_xor_ps(vi, vneg);
                float *mdst = OUT + ((size_t)mr * W + mir_c) * 2;
                _mm512_storeu_ps(mdst,      _mm512_permutex2var_ps(vr, rev_lo, nvi));
                _mm512_storeu_ps(mdst + 16, _mm512_permutex2var_ps(vr, rev_hi, nvi));
            }
        } else {
            for (int r = 0; r < H; ++r) {
                int mr = (r == 0) ? 0 : (H - r);
                float *dst = OUT + ((size_t)r * W + c0) * 2;
                float *mdst_row = OUT + (size_t)mr * W * 2;
                for (int l = 0; l < ccnt; ++l) {
                    float rv = or_[r * 16 + l];
                    float iv = oi[r * 16 + l];
                    dst[2 * l]     = rv;
                    dst[2 * l + 1] = iv;
                    int c = c0 + l;
                    if (c > 0 && c < M) {
                        int mc = W - c;
                        mdst_row[2 * mc]     = rv;
                        mdst_row[2 * mc + 1] = -iv;
                    }
                }
            }
        }
    }

    return (PyObject *)out_arr;
}

static PyMethodDef Methods[] = {
    {"rfft2_full", fast_rfft2_full, METH_VARARGS, "Fast zero-copy strip-layout AVX-512 2D real FFT"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_fast_fft", NULL, -1, Methods
};

PyMODINIT_FUNC PyInit__fast_fft(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
