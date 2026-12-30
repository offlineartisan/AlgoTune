#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <immintrin.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <memory>

// Self-contained AVX-512 vertical-16 2D Complex FFT with:
// - Stockham mixed-radix (2,3,4,5) + Recursive Rader's algorithm for any prime p >= 7!
//   (e.g. 1860 = 4*3*5*31 -> Rader-31 uses exact length-30 = 2*3*5 FFT, zero padding!)
// - 16x16 AVX-512 in-register transpose + anti-aliasing padded tiled mid buffer + zero-memcpy Pass 2!

static constexpr double PI = 3.141592653589793238462643383279502884;

struct AlignedVec512 {
    __m512* ptr = nullptr;
    size_t cap = 0;
    ~AlignedVec512() { if (ptr) std::free(ptr); }
    void ensure(size_t n) {
        if (n > cap) {
            if (ptr) std::free(ptr);
            cap = n;
            if (posix_memalign((void**)&ptr, 64, n * sizeof(__m512)) != 0) ptr = nullptr;
        }
    }
};

static inline void transpose16x16_ps(__m512 r[16]) {
    __m512 t[16], u[16], v[16];
    for (int i = 0; i < 16; i += 2) {
        t[i]     = _mm512_unpacklo_ps(r[i], r[i + 1]);
        t[i + 1] = _mm512_unpackhi_ps(r[i], r[i + 1]);
    }
    for (int g = 0; g < 16; g += 4) {
        u[g + 0] = _mm512_shuffle_ps(t[g + 0], t[g + 2], 0x44);
        u[g + 1] = _mm512_shuffle_ps(t[g + 0], t[g + 2], 0xEE);
        u[g + 2] = _mm512_shuffle_ps(t[g + 1], t[g + 3], 0x44);
        u[g + 3] = _mm512_shuffle_ps(t[g + 1], t[g + 3], 0xEE);
    }
    for (int k = 0; k < 4; ++k) {
        v[k + 0]  = _mm512_shuffle_f32x4(u[k + 0], u[k + 4], 0x44);
        v[k + 4]  = _mm512_shuffle_f32x4(u[k + 0], u[k + 4], 0xEE);
        v[k + 8]  = _mm512_shuffle_f32x4(u[k + 8], u[k + 12], 0x44);
        v[k + 12] = _mm512_shuffle_f32x4(u[k + 8], u[k + 12], 0xEE);
    }
    for (int k = 0; k < 4; ++k) {
        r[k + 0]  = _mm512_shuffle_f32x4(v[k + 0], v[k + 8], 0x88);
        r[k + 4]  = _mm512_shuffle_f32x4(v[k + 0], v[k + 8], 0xDD);
        r[k + 8]  = _mm512_shuffle_f32x4(v[k + 4], v[k + 12], 0x88);
        r[k + 12] = _mm512_shuffle_f32x4(v[k + 4], v[k + 12], 0xDD);
    }
}

static int find_primitive_root(int p) {
    int phi = p - 1;
    std::vector<int> facs;
    int t = phi;
    for (int f = 2; f * f <= t; ++f) {
        if (t % f == 0) { facs.push_back(f); while (t % f == 0) t /= f; }
    }
    if (t > 1) facs.push_back(t);
    auto powmod = [&](int a, int e) {
        long long res = 1, base = a;
        while (e > 0) {
            if (e & 1) res = (res * base) % p;
            base = (base * base) % p;
            e >>= 1;
        }
        return (int)res;
    };
    for (int g = 2; g < p; ++g) {
        bool ok = true;
        for (int f : facs) if (powmod(g, phi / f) == 1) { ok = false; break; }
        if (ok) return g;
    }
    return 1;
}

struct CFFTPlan;

struct RaderPlan {
    int P, L;
    std::vector<int> perm_in, perm_out;
    std::vector<float> Bfft_r, Bfft_i;
    std::unique_ptr<CFFTPlan> sub;
};

struct CFFTPlan {
    int N;
    std::vector<int> radices;
    std::vector<float> tw_r, tw_i;
    std::vector<int> stage_off, rader_idx;
    std::vector<RaderPlan> raders;
    int scratch_needed = 0;
};

static std::unique_ptr<CFFTPlan> build_cfft_plan(int N);

static RaderPlan make_rader_plan(int P) {
    RaderPlan rp;
    rp.P = P;
    int L = P - 1;
    rp.L = L;
    int g = find_primitive_root(P);
    rp.perm_in.resize(L);
    rp.perm_out.resize(L);
    int cur = 1;
    for (int k = 0; k < L; ++k) { rp.perm_in[k] = cur; cur = (cur * g) % P; }
    for (int k = 0; k < L; ++k) rp.perm_out[k] = rp.perm_in[(L - k) % L];

    std::vector<double> br(L), bi(L);
    for (int k = 0; k < L; ++k) {
        double ang = -2.0 * PI * (double)rp.perm_out[k] / (double)P;
        br[k] = std::cos(ang); bi[k] = std::sin(ang);
    }
    rp.Bfft_r.resize(L); rp.Bfft_i.resize(L);
    double invL = 1.0 / (double)L;
    for (int m = 0; m < L; ++m) {
        double sr = 0.0, si = 0.0;
        for (int k = 0; k < L; ++k) {
            double ang = -2.0 * PI * (double)((k * m) % L) / (double)L;
            double c = std::cos(ang), s = std::sin(ang);
            sr += br[k] * c - bi[k] * s;
            si += br[k] * s + bi[k] * c;
        }
        rp.Bfft_r[m] = (float)(sr * invL);
        rp.Bfft_i[m] = (float)(si * invL);
    }
    rp.sub = build_cfft_plan(L);
    return rp;
}

static std::unique_ptr<CFFTPlan> build_cfft_plan(int N) {
    auto plan = std::make_unique<CFFTPlan>();
    plan->N = N;
    int rem = N;
    while (rem % 4 == 0) { plan->radices.push_back(4); rem /= 4; }
    while (rem % 2 == 0) { plan->radices.push_back(2); rem /= 2; }
    while (rem % 3 == 0) { plan->radices.push_back(3); rem /= 3; }
    while (rem % 5 == 0) { plan->radices.push_back(5); rem /= 5; }
    for (int p = 7; p * p <= rem; p += 2) {
        while (rem % p == 0) { plan->radices.push_back(p); rem /= p; }
    }
    if (rem > 1) plan->radices.push_back(rem);

    int m = 1, max_sub = 0;
    for (int r : plan->radices) {
        plan->stage_off.push_back((int)plan->tw_r.size());
        int rm = r * m;
        for (int j = 0; j < m; ++j) {
            for (int k = 1; k < r; ++k) {
                double ang = -2.0 * PI * (double)(k * j) / (double)rm;
                plan->tw_r.push_back((float)std::cos(ang));
                plan->tw_i.push_back((float)std::sin(ang));
            }
        }
        if (r != 2 && r != 3 && r != 4 && r != 5) {
            plan->rader_idx.push_back((int)plan->raders.size());
            RaderPlan rp = make_rader_plan(r);
            int need = 2 * rp.L + rp.sub->scratch_needed;
            if (need > max_sub) max_sub = need;
            plan->raders.push_back(std::move(rp));
        } else {
            plan->rader_idx.push_back(-1);
        }
        m = rm;
    }
    plan->scratch_needed = max_sub;
    return plan;
}

static std::unordered_map<int, std::unique_ptr<CFFTPlan>> g_plans;
static const CFFTPlan& get_plan(int N) {
    auto it = g_plans.find(N);
    if (it != g_plans.end()) return *it->second;
    auto p = build_cfft_plan(N);
    const CFFTPlan& ref = *p;
    g_plans[N] = std::move(p);
    return ref;
}

// Executes FFT on (src_r, src_i) using work buffers (ar, ai, br, bi).
// Returns pointer pair (res_r, res_i) where final output resides (either ar/ai or br/bi) -> ZERO final memcpy!
static void exec_cfft_v16_out(const CFFTPlan& plan,
                              const __m512* __restrict__ src_r, const __m512* __restrict__ src_i,
                              __m512* __restrict__ ar, __m512* __restrict__ ai,
                              __m512* __restrict__ br, __m512* __restrict__ bi,
                              __m512* __restrict__ scr_r, __m512* __restrict__ scr_i,
                              __m512*& res_r, __m512*& res_i) {
    const int N = plan.N;
    if (N <= 1) {
        if (src_r != ar) { ar[0] = src_r[0]; ai[0] = src_i[0]; }
        res_r = ar; res_i = ai;
        return;
    }
    const __m512 *in_r = src_r, *in_i = src_i;
    __m512 *out_r = (src_r == ar) ? br : ar;
    __m512 *out_i = (src_i == ai) ? bi : ai;
    int m = 1;

    static const __m512 c3_r = _mm512_set1_ps(-0.5f), c3_i = _mm512_set1_ps(-0.8660254037844386f);
    static const __m512 c5_1 = _mm512_set1_ps(0.30901699437494745f), s5_1 = _mm512_set1_ps(0.9510565162951535f);
    static const __m512 c5_2 = _mm512_set1_ps(-0.8090169943749473f), s5_2 = _mm512_set1_ps(0.5877852522924732f);
    static const __m512 neg0 = _mm512_set1_ps(-0.0f);

    for (size_t st = 0; st < plan.radices.size(); ++st) {
        int r = plan.radices[st];
        int q = N / (r * m);
        const float* twr = plan.tw_r.data() + plan.stage_off[st];
        const float* twi = plan.tw_i.data() + plan.stage_off[st];

        if (r == 4) {
            for (int j = 0; j < m; ++j) {
                __m512 w1r = _mm512_set1_ps(twr[3*j+0]), w1i = _mm512_set1_ps(twi[3*j+0]);
                __m512 w2r = _mm512_set1_ps(twr[3*j+1]), w2i = _mm512_set1_ps(twi[3*j+1]);
                __m512 w3r = _mm512_set1_ps(twr[3*j+2]), w3i = _mm512_set1_ps(twi[3*j+2]);
                for (int k = 0; k < q; ++k) {
                    int i0 = k*m+j, i1 = (q+k)*m+j, i2 = (2*q+k)*m+j, i3 = (3*q+k)*m+j;
                    __m512 x0r = in_r[i0], x0i = in_i[i0];
                    __m512 t1r = in_r[i1], t1i = in_i[i1], t2r = in_r[i2], t2i = in_i[i2], t3r = in_r[i3], t3i = in_i[i3];
                    __m512 x1r = _mm512_fmsub_ps(t1r, w1r, _mm512_mul_ps(t1i, w1i)), x1i = _mm512_fmadd_ps(t1r, w1i, _mm512_mul_ps(t1i, w1r));
                    __m512 x2r = _mm512_fmsub_ps(t2r, w2r, _mm512_mul_ps(t2i, w2i)), x2i = _mm512_fmadd_ps(t2r, w2i, _mm512_mul_ps(t2i, w2r));
                    __m512 x3r = _mm512_fmsub_ps(t3r, w3r, _mm512_mul_ps(t3i, w3i)), x3i = _mm512_fmadd_ps(t3r, w3i, _mm512_mul_ps(t3i, w3r));
                    __m512 a0r = _mm512_add_ps(x0r, x2r), a0i = _mm512_add_ps(x0i, x2i);
                    __m512 a1r = _mm512_sub_ps(x0r, x2r), a1i = _mm512_sub_ps(x0i, x2i);
                    __m512 a2r = _mm512_add_ps(x1r, x3r), a2i = _mm512_add_ps(x1i, x3i);
                    __m512 a3r = _mm512_sub_ps(x1r, x3r), a3i = _mm512_sub_ps(x1i, x3i);
                    int o0 = (k*4+0)*m+j, o1 = (k*4+1)*m+j, o2 = (k*4+2)*m+j, o3 = (k*4+3)*m+j;
                    out_r[o0] = _mm512_add_ps(a0r, a2r); out_i[o0] = _mm512_add_ps(a0i, a2i);
                    out_r[o2] = _mm512_sub_ps(a0r, a2r); out_i[o2] = _mm512_sub_ps(a0i, a2i);
                    out_r[o1] = _mm512_add_ps(a1r, a3i); out_i[o1] = _mm512_sub_ps(a1i, a3r);
                    out_r[o3] = _mm512_sub_ps(a1r, a3i); out_i[o3] = _mm512_add_ps(a1i, a3r);
                }
            }
        } else if (r == 2) {
            for (int j = 0; j < m; ++j) {
                __m512 w1r = _mm512_set1_ps(twr[j]), w1i = _mm512_set1_ps(twi[j]);
                for (int k = 0; k < q; ++k) {
                    int i0 = k*m+j, i1 = (q+k)*m+j;
                    __m512 x0r = in_r[i0], x0i = in_i[i0], t1r = in_r[i1], t1i = in_i[i1];
                    __m512 x1r = _mm512_fmsub_ps(t1r, w1r, _mm512_mul_ps(t1i, w1i)), x1i = _mm512_fmadd_ps(t1r, w1i, _mm512_mul_ps(t1i, w1r));
                    int o0 = (k*2+0)*m+j, o1 = (k*2+1)*m+j;
                    out_r[o0] = _mm512_add_ps(x0r, x1r); out_i[o0] = _mm512_add_ps(x0i, x1i);
                    out_r[o1] = _mm512_sub_ps(x0r, x1r); out_i[o1] = _mm512_sub_ps(x0i, x1i);
                }
            }
        } else if (r == 3) {
            for (int j = 0; j < m; ++j) {
                __m512 w1r = _mm512_set1_ps(twr[2*j+0]), w1i = _mm512_set1_ps(twi[2*j+0]);
                __m512 w2r = _mm512_set1_ps(twr[2*j+1]), w2i = _mm512_set1_ps(twi[2*j+1]);
                for (int k = 0; k < q; ++k) {
                    int i0 = k*m+j, i1 = (q+k)*m+j, i2 = (2*q+k)*m+j;
                    __m512 x0r = in_r[i0], x0i = in_i[i0], t1r = in_r[i1], t1i = in_i[i1], t2r = in_r[i2], t2i = in_i[i2];
                    __m512 x1r = _mm512_fmsub_ps(t1r, w1r, _mm512_mul_ps(t1i, w1i)), x1i = _mm512_fmadd_ps(t1r, w1i, _mm512_mul_ps(t1i, w1r));
                    __m512 x2r = _mm512_fmsub_ps(t2r, w2r, _mm512_mul_ps(t2i, w2i)), x2i = _mm512_fmadd_ps(t2r, w2i, _mm512_mul_ps(t2i, w2r));
                    __m512 sr = _mm512_add_ps(x1r, x2r), si = _mm512_add_ps(x1i, x2i);
                    __m512 dr = _mm512_sub_ps(x1r, x2r), di = _mm512_sub_ps(x1i, x2i);
                    __m512 mr = _mm512_fmadd_ps(c3_r, sr, x0r), mi = _mm512_fmadd_ps(c3_r, si, x0i);
                    __m512 nr = _mm512_mul_ps(c3_i, di), ni = _mm512_mul_ps(c3_i, dr);
                    int o0 = (k*3+0)*m+j, o1 = (k*3+1)*m+j, o2 = (k*3+2)*m+j;
                    out_r[o0] = _mm512_add_ps(x0r, sr); out_i[o0] = _mm512_add_ps(x0i, si);
                    out_r[o1] = _mm512_sub_ps(mr, nr);  out_i[o1] = _mm512_add_ps(mi, ni);
                    out_r[o2] = _mm512_add_ps(mr, nr);  out_i[o2] = _mm512_sub_ps(mi, ni);
                }
            }
        } else if (r == 5) {
            for (int j = 0; j < m; ++j) {
                __m512 w1r = _mm512_set1_ps(twr[4*j+0]), w1i = _mm512_set1_ps(twi[4*j+0]);
                __m512 w2r = _mm512_set1_ps(twr[4*j+1]), w2i = _mm512_set1_ps(twi[4*j+1]);
                __m512 w3r = _mm512_set1_ps(twr[4*j+2]), w3i = _mm512_set1_ps(twi[4*j+2]);
                __m512 w4r = _mm512_set1_ps(twr[4*j+3]), w4i = _mm512_set1_ps(twi[4*j+3]);
                for (int k = 0; k < q; ++k) {
                    int i0 = k*m+j, i1 = (q+k)*m+j, i2 = (2*q+k)*m+j, i3 = (3*q+k)*m+j, i4 = (4*q+k)*m+j;
                    __m512 x0r = in_r[i0], x0i = in_i[i0];
                    __m512 t1r = in_r[i1], t1i = in_i[i1], t2r = in_r[i2], t2i = in_i[i2], t3r = in_r[i3], t3i = in_i[i3], t4r = in_r[i4], t4i = in_i[i4];
                    __m512 x1r = _mm512_fmsub_ps(t1r, w1r, _mm512_mul_ps(t1i, w1i)), x1i = _mm512_fmadd_ps(t1r, w1i, _mm512_mul_ps(t1i, w1r));
                    __m512 x2r = _mm512_fmsub_ps(t2r, w2r, _mm512_mul_ps(t2i, w2i)), x2i = _mm512_fmadd_ps(t2r, w2i, _mm512_mul_ps(t2i, w2r));
                    __m512 x3r = _mm512_fmsub_ps(t3r, w3r, _mm512_mul_ps(t3i, w3i)), x3i = _mm512_fmadd_ps(t3r, w3i, _mm512_mul_ps(t3i, w3r));
                    __m512 x4r = _mm512_fmsub_ps(t4r, w4r, _mm512_mul_ps(t4i, w4i)), x4i = _mm512_fmadd_ps(t4r, w4i, _mm512_mul_ps(t4i, w4r));
                    __m512 s1r = _mm512_add_ps(x1r, x4r), s1i = _mm512_add_ps(x1i, x4i);
                    __m512 d1r = _mm512_sub_ps(x1r, x4r), d1i = _mm512_sub_ps(x1i, x4i);
                    __m512 s2r = _mm512_add_ps(x2r, x3r), s2i = _mm512_add_ps(x2i, x3i);
                    __m512 d2r = _mm512_sub_ps(x2r, x3r), d2i = _mm512_sub_ps(x2i, x3i);
                    int o0 = (k*5+0)*m+j, o1 = (k*5+1)*m+j, o2 = (k*5+2)*m+j, o3 = (k*5+3)*m+j, o4 = (k*5+4)*m+j;
                    out_r[o0] = _mm512_add_ps(x0r, _mm512_add_ps(s1r, s2r));
                    out_i[o0] = _mm512_add_ps(x0i, _mm512_add_ps(s1i, s2i));
                    __m512 ar1 = _mm512_fmadd_ps(c5_1, s1r, _mm512_fmadd_ps(c5_2, s2r, x0r));
                    __m512 ai1 = _mm512_fmadd_ps(c5_1, s1i, _mm512_fmadd_ps(c5_2, s2i, x0i));
                    __m512 br1 = _mm512_fmadd_ps(s5_1, d1i, _mm512_mul_ps(s5_2, d2i));
                    __m512 bi1 = _mm512_fmadd_ps(s5_1, d1r, _mm512_mul_ps(s5_2, d2r));
                    out_r[o1] = _mm512_add_ps(ar1, br1); out_i[o1] = _mm512_sub_ps(ai1, bi1);
                    out_r[o4] = _mm512_sub_ps(ar1, br1); out_i[o4] = _mm512_add_ps(ai1, bi1);
                    __m512 ar2 = _mm512_fmadd_ps(c5_2, s1r, _mm512_fmadd_ps(c5_1, s2r, x0r));
                    __m512 ai2 = _mm512_fmadd_ps(c5_2, s1i, _mm512_fmadd_ps(c5_1, s2i, x0i));
                    __m512 br2 = _mm512_fmsub_ps(s5_2, d1i, _mm512_mul_ps(s5_1, d2i));
                    __m512 bi2 = _mm512_fmsub_ps(s5_2, d1r, _mm512_mul_ps(s5_1, d2r));
                    out_r[o2] = _mm512_add_ps(ar2, br2); out_i[o2] = _mm512_sub_ps(ai2, bi2);
                    out_r[o3] = _mm512_sub_ps(ar2, br2); out_i[o3] = _mm512_add_ps(ai2, bi2);
                }
            }
        } else {
            const RaderPlan& rp = plan.raders[plan.rader_idx[st]];
            const int L = rp.L;
            __m512* ra_r = scr_r;
            __m512* ra_i = scr_i;
            __m512* rb_r = scr_r + L;
            __m512* rb_i = scr_i + L;
            __m512* sub_scr_r = scr_r + 2 * L;
            __m512* sub_scr_i = scr_i + 2 * L;
            const int* pin = rp.perm_in.data();
            const int* pout = rp.perm_out.data();
            const float* kfr = rp.Bfft_r.data();
            const float* kfi = rp.Bfft_i.data();

            for (int j = 0; j < m; ++j) {
                const float* twr_j = twr + (size_t)j * (r - 1);
                const float* twi_j = twi + (size_t)j * (r - 1);
                for (int k = 0; k < q; ++k) {
                    __m512 x0r = in_r[k * m + j], x0i = in_i[k * m + j];
                    if (j == 0) {
                        for (int idx = 0; idx < L; ++idx) {
                            int p = pin[idx];
                            int src_i = (p * q + k) * m;
                            ra_r[idx] = in_r[src_i];
                            ra_i[idx] = in_i[src_i];
                        }
                    } else {
                        for (int idx = 0; idx < L; ++idx) {
                            int p = pin[idx];
                            int src_i = (p * q + k) * m + j;
                            __m512 xr = in_r[src_i], xi = in_i[src_i];
                            __m512 wr = _mm512_set1_ps(twr_j[p - 1]), wi = _mm512_set1_ps(twi_j[p - 1]);
                            ra_r[idx] = _mm512_fmsub_ps(xr, wr, _mm512_mul_ps(xi, wi));
                            ra_i[idx] = _mm512_fmadd_ps(xr, wi, _mm512_mul_ps(xi, wr));
                        }
                    }

                    __m512 *fr, *fi;
                    exec_cfft_v16_out(*rp.sub, ra_r, ra_i, ra_r, ra_i, rb_r, rb_i, sub_scr_r, sub_scr_i, fr, fi);

                    out_r[(k * r) * m + j] = _mm512_add_ps(x0r, fr[0]);
                    out_i[(k * r) * m + j] = _mm512_add_ps(x0i, fi[0]);

                    for (int idx = 0; idx < L; ++idx) {
                        __m512 ar_p = fr[idx], ai_p = fi[idx];
                        __m512 kr = _mm512_set1_ps(kfr[idx]), ki = _mm512_set1_ps(kfi[idx]);
                        __m512 pr = _mm512_fmsub_ps(ar_p, kr, _mm512_mul_ps(ai_p, ki));
                        __m512 pi = _mm512_fmadd_ps(ar_p, ki, _mm512_mul_ps(ai_p, kr));
                        fr[idx] = pr;
                        fi[idx] = _mm512_xor_ps(pi, neg0);
                    }

                    __m512 *ir, *ii;
                    exec_cfft_v16_out(*rp.sub, fr, fi, ra_r, ra_i, rb_r, rb_i, sub_scr_r, sub_scr_i, ir, ii);

                    for (int idx = 0; idx < L; ++idx) {
                        int p = pout[idx];
                        int oidx = (k * r + p) * m + j;
                        out_r[oidx] = _mm512_add_ps(x0r, ir[idx]);
                        out_i[oidx] = _mm512_sub_ps(x0i, ii[idx]);
                    }
                }
            }
        }
        m *= r;
        in_r = out_r;
        in_i = out_i;
        out_r = (in_r == ar) ? br : ar;
        out_i = (in_i == ai) ? bi : ai;
    }
    res_r = const_cast<__m512*>(in_r);
    res_i = const_cast<__m512*>(in_i);
}

static AlignedVec512 g_ar, g_ai, g_br, g_bi, g_scr_r, g_scr_i, g_mid_tr, g_mid_ti;

static PyObject* fft2_avx512(PyObject* self, PyObject* args) {
    PyObject* in_obj;
    if (!PyArg_ParseTuple(args, "O", &in_obj)) return nullptr;

    PyArrayObject* arr = (PyArrayObject*)PyArray_FROM_OTF(in_obj, NPY_COMPLEX128, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!arr) return nullptr;
    if (PyArray_NDIM(arr) != 2) { Py_DECREF(arr); Py_RETURN_NONE; }

    int R = (int)PyArray_DIM(arr, 0);
    int C = (int)PyArray_DIM(arr, 1);
    if (R <= 0 || C <= 0) { Py_DECREF(arr); Py_RETURN_NONE; }

    const double* src = (const double*)PyArray_DATA(arr);
    const CFFTPlan& planC = get_plan(C);
    const CFFTPlan& planR = get_plan(R);

    int R_blks = (R + 15) >> 4;
    int C_blks = (C + 15) >> 4;
    int R_pad = R_blks * 16;
    int R_stride = R_pad + 3; // odd cache-line stride eliminates L1/L2 set-aliasing!
    int C_pad = C_blks * 16;
    int maxN = std::max(R_pad, C_pad);
    int maxScr = std::max(planC.scratch_needed, planR.scratch_needed);

    g_ar.ensure(maxN); g_ai.ensure(maxN);
    g_br.ensure(maxN); g_bi.ensure(maxN);
    if (maxScr > 0) { g_scr_r.ensure(maxScr); g_scr_i.ensure(maxScr); }

    g_mid_tr.ensure((size_t)C_blks * R_stride);
    g_mid_ti.ensure((size_t)C_blks * R_stride);
    __m512* __restrict__ mid_r = g_mid_tr.ptr;
    __m512* __restrict__ mid_i = g_mid_ti.ptr;

    __m512 *ar = g_ar.ptr, *ai = g_ai.ptr, *br = g_br.ptr, *bi = g_bi.ptr;
    __m512 *scr_r = g_scr_r.ptr, *scr_i = g_scr_i.ptr;

    const __m512i deint_re = _mm512_set_epi32(30,28,26,24,22,20,18,16,14,12,10,8,6,4,2,0);
    const __m512i deint_im = _mm512_set_epi32(31,29,27,25,23,21,19,17,15,13,11,9,7,5,3,1);
    const __m512i int_lo = _mm512_set_epi32(23,22,21,20, 7,6,5,4, 19,18,17,16, 3,2,1,0);
    const __m512i int_hi = _mm512_set_epi32(31,30,29,28, 15,14,13,12, 27,26,25,24, 11,10,9,8);

    // Pass 1: FFT along rows (length C)
    for (int rb = 0; rb < R_blks; ++rb) {
        int r0 = rb * 16;
        int b = std::min(16, R - r0);
        for (int cb = 0; cb < C_blks; ++cb) {
            int c0 = cb * 16;
            int cw = std::min(16, C - c0);
            __m512 tr[16], ti[16];
            if (cw == 16) {
                for (int l = 0; l < b; ++l) {
                    const double* p = src + 2 * ((size_t)(r0 + l) * C + c0);
                    __m256 f0 = _mm512_cvtpd_ps(_mm512_loadu_pd(p + 0));
                    __m256 f1 = _mm512_cvtpd_ps(_mm512_loadu_pd(p + 8));
                    __m256 f2 = _mm512_cvtpd_ps(_mm512_loadu_pd(p + 16));
                    __m256 f3 = _mm512_cvtpd_ps(_mm512_loadu_pd(p + 24));
                    __m512 v0 = _mm512_insertf32x8(_mm512_castps256_ps512(f0), f1, 1);
                    __m512 v1 = _mm512_insertf32x8(_mm512_castps256_ps512(f2), f3, 1);
                    tr[l] = _mm512_permutex2var_ps(v0, deint_re, v1);
                    ti[l] = _mm512_permutex2var_ps(v0, deint_im, v1);
                }
                for (int l = b; l < 16; ++l) { tr[l] = _mm512_setzero_ps(); ti[l] = _mm512_setzero_ps(); }
            } else {
                alignas(64) float buf_r[16], buf_i[16];
                for (int l = 0; l < b; ++l) {
                    const double* p = src + 2 * ((size_t)(r0 + l) * C + c0);
                    for (int j = 0; j < cw; ++j) { buf_r[j] = (float)p[2 * j]; buf_i[j] = (float)p[2 * j + 1]; }
                    for (int j = cw; j < 16; ++j) { buf_r[j] = 0.0f; buf_i[j] = 0.0f; }
                    tr[l] = _mm512_load_ps(buf_r);
                    ti[l] = _mm512_load_ps(buf_i);
                }
                for (int l = b; l < 16; ++l) { tr[l] = _mm512_setzero_ps(); ti[l] = _mm512_setzero_ps(); }
            }
            transpose16x16_ps(tr);
            transpose16x16_ps(ti);
            for (int j = 0; j < cw; ++j) { ar[c0 + j] = tr[j]; ai[c0 + j] = ti[j]; }
        }

        __m512 *res_r, *res_i;
        exec_cfft_v16_out(planC, ar, ai, ar, ai, br, bi, scr_r, scr_i, res_r, res_i);

        for (int cb = 0; cb < C_blks; ++cb) {
            int c0 = cb * 16;
            int cw = std::min(16, C - c0);
            __m512 tr[16], ti[16];
            for (int j = 0; j < cw; ++j) { tr[j] = res_r[c0 + j]; ti[j] = res_i[c0 + j]; }
            for (int j = cw; j < 16; ++j) { tr[j] = _mm512_setzero_ps(); ti[j] = _mm512_setzero_ps(); }
            transpose16x16_ps(tr);
            transpose16x16_ps(ti);
            __m512* dr = mid_r + (size_t)cb * R_stride + r0;
            __m512* di = mid_i + (size_t)cb * R_stride + r0;
            for (int l = 0; l < b; ++l) { dr[l] = tr[l]; di[l] = ti[l]; }
        }
    }

    npy_intp dims[2] = {R, C};
    PyArrayObject* out_arr = (PyArrayObject*)PyArray_SimpleNew(2, dims, NPY_COMPLEX64);
    if (!out_arr) { Py_DECREF(arr); return nullptr; }
    float* __restrict__ dst = (float*)PyArray_DATA(out_arr);

    // Pass 2: ZERO memcpy on load! Read mid_r/mid_i directly into Stage 0!
    alignas(64) float sr[16], si[16];
    for (int cb = 0; cb < C_blks; ++cb) {
        int c0 = cb * 16;
        int cw = std::min(16, C - c0);
        const __m512* in_r = mid_r + (size_t)cb * R_stride;
        const __m512* in_i = mid_i + (size_t)cb * R_stride;

        __m512 *res_r, *res_i;
        exec_cfft_v16_out(planR, in_r, in_i, ar, ai, br, bi, scr_r, scr_i, res_r, res_i);

        if (cw == 16) {
            for (int r = 0; r < R; ++r) {
                __m512 vr = res_r[r], vi = res_i[r];
                __m512 lo = _mm512_unpacklo_ps(vr, vi);
                __m512 hi = _mm512_unpackhi_ps(vr, vi);
                __m512 out0 = _mm512_permutex2var_ps(lo, int_lo, hi);
                __m512 out1 = _mm512_permutex2var_ps(lo, int_hi, hi);
                float* dptr = dst + 2 * ((size_t)r * C + c0);
                _mm512_storeu_ps(dptr, out0);
                _mm512_storeu_ps(dptr + 16, out1);
            }
        } else {
            for (int r = 0; r < R; ++r) {
                _mm512_store_ps(sr, res_r[r]);
                _mm512_store_ps(si, res_i[r]);
                float* dptr = dst + 2 * ((size_t)r * C + c0);
                for (int l = 0; l < cw; ++l) { dptr[2 * l] = sr[l]; dptr[2 * l + 1] = si[l]; }
            }
        }
    }

    Py_DECREF(arr);
    return (PyObject*)out_arr;
}

static PyMethodDef Methods[] = {
    {"fft2_avx512", fft2_avx512, METH_VARARGS, "Self-contained Rader+AVX-512 vertical-16 2D Complex FFT"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_fft2_ext", nullptr, -1, Methods
};

PyMODINIT_FUNC PyInit__fft2_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
