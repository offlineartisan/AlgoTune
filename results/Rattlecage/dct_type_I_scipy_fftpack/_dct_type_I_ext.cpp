#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <immintrin.h>
#include <cmath>
#include <vector>
#include <cstdint>
#include <cstring>
#include <algorithm>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// Ultra-fast AVX-512 8-wide float64 batched 2D DCT-I for N=1959 (M=1958, H=979=11*89)
// Uses 8x8 AVX-512 in-register matrix transposes + fused Rader-89 (length-88 = 8*11)!

struct V8 {
    static inline __m512d load(const double* p) { return _mm512_loadu_pd(p); }
    static inline void store(double* p, __m512d v) { _mm512_storeu_pd(p, v); }
    static inline __m512d set1(double x) { return _mm512_set1_pd(x); }
    static inline __m512d zero() { return _mm512_setzero_pd(); }
    static inline __m512d add(__m512d a, __m512d b) { return _mm512_add_pd(a, b); }
    static inline __m512d sub(__m512d a, __m512d b) { return _mm512_sub_pd(a, b); }
    static inline __m512d mul(__m512d a, __m512d b) { return _mm512_mul_pd(a, b); }
    static inline __m512d fmadd(__m512d a, __m512d b, __m512d c) { return _mm512_fmadd_pd(a, b, c); }
    static inline __m512d fnmadd(__m512d a, __m512d b, __m512d c) { return _mm512_fnmadd_pd(a, b, c); }
    static inline __m512d fmsub(__m512d a, __m512d b, __m512d c) { return _mm512_fmsub_pd(a, b, c); }
};

// In-register 8x8 double matrix transpose using AVX-512!
static inline void transpose_8x8_pd(const double* __restrict__ src, int lds,
                                    double* __restrict__ dst) {
    __m512d r0 = _mm512_loadu_pd(src + 0 * lds);
    __m512d r1 = _mm512_loadu_pd(src + 1 * lds);
    __m512d r2 = _mm512_loadu_pd(src + 2 * lds);
    __m512d r3 = _mm512_loadu_pd(src + 3 * lds);
    __m512d r4 = _mm512_loadu_pd(src + 4 * lds);
    __m512d r5 = _mm512_loadu_pd(src + 5 * lds);
    __m512d r6 = _mm512_loadu_pd(src + 6 * lds);
    __m512d r7 = _mm512_loadu_pd(src + 7 * lds);

    __m512d t0 = _mm512_unpacklo_pd(r0, r1);
    __m512d t1 = _mm512_unpackhi_pd(r0, r1);
    __m512d t2 = _mm512_unpacklo_pd(r2, r3);
    __m512d t3 = _mm512_unpackhi_pd(r2, r3);
    __m512d t4 = _mm512_unpacklo_pd(r4, r5);
    __m512d t5 = _mm512_unpackhi_pd(r4, r5);
    __m512d t6 = _mm512_unpacklo_pd(r6, r7);
    __m512d t7 = _mm512_unpackhi_pd(r6, r7);

    __m512d u0 = _mm512_shuffle_f64x2(t0, t2, 0x88);
    __m512d u1 = _mm512_shuffle_f64x2(t1, t3, 0x88);
    __m512d u2 = _mm512_shuffle_f64x2(t0, t2, 0xdd);
    __m512d u3 = _mm512_shuffle_f64x2(t1, t3, 0xdd);
    __m512d u4 = _mm512_shuffle_f64x2(t4, t6, 0x88);
    __m512d u5 = _mm512_shuffle_f64x2(t5, t7, 0x88);
    __m512d u6 = _mm512_shuffle_f64x2(t4, t6, 0xdd);
    __m512d u7 = _mm512_shuffle_f64x2(t5, t7, 0xdd);

    _mm512_storeu_pd(dst + 0 * 8, _mm512_shuffle_f64x2(u0, u4, 0x88));
    _mm512_storeu_pd(dst + 1 * 8, _mm512_shuffle_f64x2(u1, u5, 0x88));
    _mm512_storeu_pd(dst + 2 * 8, _mm512_shuffle_f64x2(u2, u6, 0x88));
    _mm512_storeu_pd(dst + 3 * 8, _mm512_shuffle_f64x2(u3, u7, 0x88));
    _mm512_storeu_pd(dst + 4 * 8, _mm512_shuffle_f64x2(u0, u4, 0xdd));
    _mm512_storeu_pd(dst + 5 * 8, _mm512_shuffle_f64x2(u1, u5, 0xdd));
    _mm512_storeu_pd(dst + 6 * 8, _mm512_shuffle_f64x2(u2, u6, 0xdd));
    _mm512_storeu_pd(dst + 7 * 8, _mm512_shuffle_f64x2(u3, u7, 0xdd));
}

template<int SIGN>
static inline void dft8(double* __restrict__ re, double* __restrict__ im, int step) {
    const int s = step * 8;
    __m512d r0 = V8::load(re + 0*s), i0 = V8::load(im + 0*s);
    __m512d r1 = V8::load(re + 1*s), i1 = V8::load(im + 1*s);
    __m512d r2 = V8::load(re + 2*s), i2 = V8::load(im + 2*s);
    __m512d r3 = V8::load(re + 3*s), i3 = V8::load(im + 3*s);
    __m512d r4 = V8::load(re + 4*s), i4 = V8::load(im + 4*s);
    __m512d r5 = V8::load(re + 5*s), i5 = V8::load(im + 5*s);
    __m512d r6 = V8::load(re + 6*s), i6 = V8::load(im + 6*s);
    __m512d r7 = V8::load(re + 7*s), i7 = V8::load(im + 7*s);

    __m512d er0 = V8::add(r0, r4), ei0 = V8::add(i0, i4);
    __m512d er1 = V8::sub(r0, r4), ei1 = V8::sub(i0, i4);
    __m512d er2 = V8::add(r2, r6), ei2 = V8::add(i2, i6);
    __m512d er3 = V8::sub(r2, r6), ei3 = V8::sub(i2, i6);

    __m512d e0r = V8::add(er0, er2), e0i = V8::add(ei0, ei2);
    __m512d e2r = V8::sub(er0, er2), e2i = V8::sub(ei0, ei2);
    __m512d e1r, e1i, e3r, e3i;
    if constexpr (SIGN < 0) {
        e1r = V8::add(er1, ei3); e1i = V8::sub(ei1, er3);
        e3r = V8::sub(er1, ei3); e3i = V8::add(ei1, er3);
    } else {
        e1r = V8::sub(er1, ei3); e1i = V8::add(ei1, er3);
        e3r = V8::add(er1, ei3); e3i = V8::sub(ei1, er3);
    }

    __m512d or0 = V8::add(r1, r5), oi0 = V8::add(i1, i5);
    __m512d or1 = V8::sub(r1, r5), oi1 = V8::sub(i1, i5);
    __m512d or2 = V8::add(r3, r7), oi2 = V8::add(i3, i7);
    __m512d or3 = V8::sub(r3, r7), oi3 = V8::sub(i3, i7);

    __m512d o0r = V8::add(or0, or2), o0i = V8::add(oi0, oi2);
    __m512d o2r = V8::sub(or0, or2), o2i = V8::sub(oi0, oi2);
    __m512d o1r, o1i, o3r, o3i;
    if constexpr (SIGN < 0) {
        o1r = V8::add(or1, oi3); o1i = V8::sub(oi1, or3);
        o3r = V8::sub(or1, oi3); o3i = V8::add(oi1, or3);
    } else {
        o1r = V8::sub(or1, oi3); o1i = V8::add(oi1, or3);
        o3r = V8::add(or1, oi3); o3i = V8::sub(oi1, or3);
    }

    const __m512d sq2 = V8::set1(0.70710678118654752440);
    __m512d t1r, t1i, t2r, t2i, t3r, t3i;
    if constexpr (SIGN < 0) {
        t1r = V8::mul(sq2, V8::add(o1r, o1i));
        t1i = V8::mul(sq2, V8::sub(o1i, o1r));
        t2r = o2i;
        t2i = V8::sub(V8::zero(), o2r);
        t3r = V8::mul(sq2, V8::sub(o3i, o3r));
        t3i = V8::mul(sq2, V8::sub(V8::zero(), V8::add(o3r, o3i)));
    } else {
        t1r = V8::mul(sq2, V8::sub(o1r, o1i));
        t1i = V8::mul(sq2, V8::add(o1r, o1i));
        t2r = V8::sub(V8::zero(), o2i);
        t2i = o2r;
        t3r = V8::mul(sq2, V8::sub(V8::zero(), V8::add(o3r, o3i)));
        t3i = V8::mul(sq2, V8::sub(o3r, o3i));
    }

    V8::store(re + 0*s, V8::add(e0r, o0r)); V8::store(im + 0*s, V8::add(e0i, o0i));
    V8::store(re + 4*s, V8::sub(e0r, o0r)); V8::store(im + 4*s, V8::sub(e0i, o0i));
    V8::store(re + 1*s, V8::add(e1r, t1r)); V8::store(im + 1*s, V8::add(e1i, t1i));
    V8::store(re + 5*s, V8::sub(e1r, t1r)); V8::store(im + 5*s, V8::sub(e1i, t1i));
    V8::store(re + 2*s, V8::add(e2r, t2r)); V8::store(im + 2*s, V8::add(e2i, t2i));
    V8::store(re + 6*s, V8::sub(e2r, t2r)); V8::store(im + 6*s, V8::sub(e2i, t2i));
    V8::store(re + 3*s, V8::add(e3r, t3r)); V8::store(im + 3*s, V8::add(e3i, t3i));
    V8::store(re + 7*s, V8::sub(e3r, t3r)); V8::store(im + 7*s, V8::sub(e3i, t3i));
}

template<int SIGN>
static inline void dft11(double* __restrict__ re, double* __restrict__ im, int step) {
    const int s = step * 8;
    __m512d r0 = V8::load(re + 0*s), i0 = V8::load(im + 0*s);
    __m512d sr0 = V8::add(V8::load(re + 1*s), V8::load(re + 10*s));
    __m512d dr0 = V8::sub(V8::load(re + 1*s), V8::load(re + 10*s));
    __m512d si0 = V8::add(V8::load(im + 1*s), V8::load(im + 10*s));
    __m512d di0 = V8::sub(V8::load(im + 1*s), V8::load(im + 10*s));

    __m512d sr1 = V8::add(V8::load(re + 2*s), V8::load(re + 9*s));
    __m512d dr1 = V8::sub(V8::load(re + 2*s), V8::load(re + 9*s));
    __m512d si1 = V8::add(V8::load(im + 2*s), V8::load(im + 9*s));
    __m512d di1 = V8::sub(V8::load(im + 2*s), V8::load(im + 9*s));

    __m512d sr2 = V8::add(V8::load(re + 3*s), V8::load(re + 8*s));
    __m512d dr2 = V8::sub(V8::load(re + 3*s), V8::load(re + 8*s));
    __m512d si2 = V8::add(V8::load(im + 3*s), V8::load(im + 8*s));
    __m512d di2 = V8::sub(V8::load(im + 3*s), V8::load(im + 8*s));

    __m512d sr3 = V8::add(V8::load(re + 4*s), V8::load(re + 7*s));
    __m512d dr3 = V8::sub(V8::load(re + 4*s), V8::load(re + 7*s));
    __m512d si3 = V8::add(V8::load(im + 4*s), V8::load(im + 7*s));
    __m512d di3 = V8::sub(V8::load(im + 4*s), V8::load(im + 7*s));

    __m512d sr4 = V8::add(V8::load(re + 5*s), V8::load(re + 6*s));
    __m512d dr4 = V8::sub(V8::load(re + 5*s), V8::load(re + 6*s));
    __m512d si4 = V8::add(V8::load(im + 5*s), V8::load(im + 6*s));
    __m512d di4 = V8::sub(V8::load(im + 5*s), V8::load(im + 6*s));

    V8::store(re + 0*s, V8::add(r0, V8::add(V8::add(sr0, sr1), V8::add(V8::add(sr2, sr3), sr4))));
    V8::store(im + 0*s, V8::add(i0, V8::add(V8::add(si0, si1), V8::add(V8::add(si2, si3), si4))));

    const __m512d c1 = V8::set1( 0.84125353283118116886);
    const __m512d c2 = V8::set1( 0.41541501300188642553);
    const __m512d c3 = V8::set1(-0.14231483827328514044);
    const __m512d c4 = V8::set1(-0.65486073394528506406);
    const __m512d c5 = V8::set1(-0.95949297361449738989);
    const __m512d s1 = V8::set1(SIGN * 0.54064081745559758211);
    const __m512d s2 = V8::set1(SIGN * 0.90963199535451837141);
    const __m512d s3 = V8::set1(SIGN * 0.98982144188093273238);
    const __m512d s4 = V8::set1(SIGN * 0.75574957435425828377);
    const __m512d s5 = V8::set1(SIGN * 0.28173255684142969771);
    const __m512d ms1 = V8::sub(V8::zero(), s1), ms2 = V8::sub(V8::zero(), s2),
                  ms3 = V8::sub(V8::zero(), s3), ms4 = V8::sub(V8::zero(), s4), ms5 = V8::sub(V8::zero(), s5);

    auto emit = [&](int k, __m512d ck1, __m512d ck2, __m512d ck3, __m512d ck4, __m512d ck5,
                    __m512d sk1, __m512d sk2, __m512d sk3, __m512d sk4, __m512d sk5) {
        __m512d ar = V8::fmadd(sr0, ck1, V8::fmadd(sr1, ck2, V8::fmadd(sr2, ck3, V8::fmadd(sr3, ck4, V8::fmadd(sr4, ck5, r0)))));
        __m512d ai = V8::fmadd(si0, ck1, V8::fmadd(si1, ck2, V8::fmadd(si2, ck3, V8::fmadd(si3, ck4, V8::fmadd(si4, ck5, i0)))));
        __m512d br = V8::fmadd(di0, sk1, V8::fmadd(di1, sk2, V8::fmadd(di2, sk3, V8::fmadd(di3, sk4, V8::mul(di4, sk5)))));
        __m512d bi = V8::fmadd(dr0, sk1, V8::fmadd(dr1, sk2, V8::fmadd(dr2, sk3, V8::fmadd(dr3, sk4, V8::mul(dr4, sk5)))));
        V8::store(re + k * s,        V8::sub(ar, br));
        V8::store(re + (11 - k) * s, V8::add(ar, br));
        V8::store(im + k * s,        V8::add(ai, bi));
        V8::store(im + (11 - k) * s, V8::sub(ai, bi));
    };

    emit(1, c1, c2, c3, c4, c5, s1, s2, s3, s4, s5);
    emit(2, c2, c4, c5, c3, c1, s2, s4, ms5, ms3, ms1);
    emit(3, c3, c5, c2, c1, c4, s3, ms5, ms2, s1, s4);
    emit(4, c4, c3, c1, c5, c2, s4, ms3, s1, s5, ms2);
    emit(5, c5, c1, c4, c2, c3, s5, ms1, s4, ms2, s3);
}

struct Plan1959 {
    bool init = false;
    double sin_j[980], cos2_j[980];
    double r2c_cos[980], r2c_sin[980];
    double tw979_r[11 * 89], tw979_i[11 * 89];
    double tw88_r[8 * 11], tw88_i[8 * 11];
    int perm_in[88];
    // Pre-permuted Rader kernel in tre[m*11 + k] order (index m + 8*k) -> eliminates Step 4 copy in forward fft88!
    double rader_kr_mk[8 * 11], rader_ki_mk[8 * 11];
    // Output scatter index for tre[m*11 + k] (index m + 8*k) -> perm_out[m + 8*k]!
    int perm_out_mk[8 * 11];

    void ensure_init() {
        if (init) return;
        init = true;
        const int M = 1958, H = 979;
        for (int j = 0; j <= H; ++j) {
            double ang = M_PI * (double)j / (double)M;
            sin_j[j] = std::sin(ang);
            cos2_j[j] = 2.0 * std::cos(ang);
            double ang2 = -M_PI * (double)j / (double)H;
            r2c_cos[j] = std::cos(ang2);
            r2c_sin[j] = std::sin(ang2);
        }
        for (int r = 0; r < 11; ++r) {
            for (int c = 0; c < 89; ++c) {
                double ang = -2.0 * M_PI * (double)(r * c) / 979.0;
                tw979_r[r * 89 + c] = std::cos(ang);
                tw979_i[r * 89 + c] = std::sin(ang);
            }
        }
        for (int m = 0; m < 8; ++m) {
            for (int j = 0; j < 11; ++j) {
                double ang = -2.0 * M_PI * (double)(m * j) / 88.0;
                tw88_r[m * 11 + j] = std::cos(ang);
                tw88_i[m * 11 + j] = std::sin(ang);
            }
        }
        int p = 1;
        for (int k = 0; k < 88; ++k) { perm_in[k] = p; p = (p * 3) % 89; }
        int pout[88];
        p = 1;
        for (int k = 0; k < 88; ++k) { pout[k] = p; p = (p * 30) % 89; }

        double wr[88], wi[88], kr[88], ki[88];
        for (int k = 0; k < 88; ++k) {
            double ang = -2.0 * M_PI * (double)pout[k] / 89.0;
            wr[k] = std::cos(ang);
            wi[k] = std::sin(ang);
        }
        for (int idx = 0; idx < 88; ++idx) {
            double sr = 0.0, si = 0.0;
            for (int k = 0; k < 88; ++k) {
                double ang = -2.0 * M_PI * (double)(k * idx) / 88.0;
                double c = std::cos(ang), s = std::sin(ang);
                sr += wr[k] * c - wi[k] * s;
                si += wr[k] * s + wi[k] * c;
            }
            kr[idx] = sr / 88.0;
            ki[idx] = si / 88.0;
        }
        // Map (m, k) -> logical index idx = m + 8*k
        for (int m = 0; m < 8; ++m) {
            for (int k = 0; k < 11; ++k) {
                int idx = m + 8 * k;
                rader_kr_mk[m * 11 + k] = kr[idx];
                rader_ki_mk[m * 11 + k] = ki[idx];
                perm_out_mk[m * 11 + k] = pout[idx];
            }
        }
    }
};

static Plan1959 g_plan;
static std::vector<double> g_mid;

// Fused forward 88-pt + Rader multiply + inverse 88-pt + add x0 + scatter!
// Zero redundant permutation copies!
static inline void rader89_fused(const double* __restrict__ in_r, const double* __restrict__ in_i,
                                 double* __restrict__ out_r, double* __restrict__ out_i,
                                 int k1, const Plan1959& pl) {
    alignas(64) double r88_r[88 * 8], r88_i[88 * 8], t88_r[88 * 8], t88_i[88 * 8];

    __m512d x0r = V8::load(in_r);
    __m512d x0i = V8::load(in_i);
    __m512d sumr = x0r, sumi = x0i;
    for (int k = 0; k < 88; ++k) {
        int idx = pl.perm_in[k] * 8;
        __m512d vr = V8::load(in_r + idx);
        __m512d vi = V8::load(in_i + idx);
        sumr = V8::add(sumr, vr);
        sumi = V8::add(sumi, vi);
        V8::store(r88_r + k * 8, vr);
        V8::store(r88_i + k * 8, vi);
    }
    V8::store(out_r + k1 * 8, sumr);
    V8::store(out_i + k1 * 8, sumi);

    // Forward 88-pt FFT: 11x dft8 -> twiddle+transpose -> 8x dft11 -> result in t88[m*11 + k] (logical m + 8*k)
    for (int j = 0; j < 11; ++j) dft8<-1>(r88_r + j * 8, r88_i + j * 8, 11);
    for (int m = 0; m < 8; ++m) {
        for (int j = 0; j < 11; ++j) {
            int src = (j + 11 * m) * 8;
            int dst = (m * 11 + j) * 8;
            __m512d vr = V8::load(r88_r + src);
            __m512d vi = V8::load(r88_i + src);
            if (m > 0 && j > 0) {
                __m512d wr = V8::set1(pl.tw88_r[m * 11 + j]);
                __m512d wi = V8::set1(pl.tw88_i[m * 11 + j]);
                __m512d nr = V8::fmsub(vr, wr, V8::mul(vi, wi));
                __m512d ni = V8::fmadd(vr, wi, V8::mul(vi, wr));
                vr = nr; vi = ni;
            }
            V8::store(t88_r + dst, vr);
            V8::store(t88_i + dst, vi);
        }
    }
    for (int m = 0; m < 8; ++m) dft11<-1>(t88_r + m * 11 * 8, t88_i + m * 11 * 8, 1);

    // Fused: multiply t88[m*11 + k] by pre-permuted Rader kernel and place directly into r88[m + 8*k]!
    for (int m = 0; m < 8; ++m) {
        for (int k = 0; k < 11; ++k) {
            int mk = m * 11 + k;
            int dst = (m + 8 * k) * 8;
            __m512d vr = V8::load(t88_r + mk * 8);
            __m512d vi = V8::load(t88_i + mk * 8);
            __m512d kr = V8::set1(pl.rader_kr_mk[mk]);
            __m512d ki = V8::set1(pl.rader_ki_mk[mk]);
            V8::store(r88_r + dst, V8::fmsub(vr, kr, V8::mul(vi, ki)));
            V8::store(r88_i + dst, V8::fmadd(vr, ki, V8::mul(vi, kr)));
        }
    }

    // Inverse 88-pt FFT: 11x dft8(+1) -> twiddle(+1)+transpose -> 8x dft11(+1) -> fused add x0 & scatter!
    for (int j = 0; j < 11; ++j) dft8<+1>(r88_r + j * 8, r88_i + j * 8, 11);
    for (int m = 0; m < 8; ++m) {
        for (int j = 0; j < 11; ++j) {
            int src = (j + 11 * m) * 8;
            int dst = (m * 11 + j) * 8;
            __m512d vr = V8::load(r88_r + src);
            __m512d vi = V8::load(r88_i + src);
            if (m > 0 && j > 0) {
                __m512d wr = V8::set1(pl.tw88_r[m * 11 + j]);
                __m512d wi = V8::set1(-pl.tw88_i[m * 11 + j]);
                __m512d nr = V8::fmsub(vr, wr, V8::mul(vi, wi));
                __m512d ni = V8::fmadd(vr, wi, V8::mul(vi, wr));
                vr = nr; vi = ni;
            }
            V8::store(t88_r + dst, vr);
            V8::store(t88_i + dst, vi);
        }
    }
    for (int m = 0; m < 8; ++m) dft11<+1>(t88_r + m * 11 * 8, t88_i + m * 11 * 8, 1);

    // Fused add x0 and scatter directly from t88[m*11 + k] to out[k1 + 11 * perm_out_mk[m*11+k]]!
    for (int m = 0; m < 8; ++m) {
        for (int k = 0; k < 11; ++k) {
            int mk = m * 11 + k;
            int dst = (k1 + 11 * pl.perm_out_mk[mk]) * 8;
            V8::store(out_r + dst, V8::add(x0r, V8::load(t88_r + mk * 8)));
            V8::store(out_i + dst, V8::add(x0i, V8::load(t88_i + mk * 8)));
        }
    }
}

static void dct1_1959_batch8(const double* __restrict__ tile_in,
                             double* __restrict__ tile_out,
                             const Plan1959& pl) {
    constexpr int M = 1958, H = 979;
    alignas(64) double zr[H * 8], zi[H * 8];
    alignas(64) double tr[H * 8], ti[H * 8];

    __m512d x0 = V8::load(tile_in + 0 * 8);
    __m512d xM = V8::load(tile_in + M * 8);
    __m512d xH = V8::load(tile_in + H * 8);

    V8::store(zr + 0 * 8, V8::add(x0, xM));
    V8::store(zi + 489 * 8, V8::add(xH, xH));

    __m512d x1_acc = V8::sub(x0, xM);
    for (int j = 1; j < H; j += 2) {
        // Odd j (j, M-j both odd -> zi)
        {
            __m512d xa = V8::load(tile_in + j * 8);
            __m512d xb = V8::load(tile_in + (M - j) * 8);
            __m512d sj = V8::add(xa, xb);
            __m512d dj = V8::sub(xa, xb);
            __m512d dj_sin = V8::mul(dj, V8::set1(pl.sin_j[j]));
            x1_acc = V8::fmadd(dj, V8::set1(pl.cos2_j[j]), x1_acc);
            V8::store(zi + (j >> 1) * 8, V8::sub(sj, dj_sin));
            V8::store(zi + ((M - j) >> 1) * 8, V8::add(sj, dj_sin));
        }
        // Even j+1 (j+1 < H, both even -> zr)
        int je = j + 1;
        if (je < H) {
            __m512d xa = V8::load(tile_in + je * 8);
            __m512d xb = V8::load(tile_in + (M - je) * 8);
            __m512d sj = V8::add(xa, xb);
            __m512d dj = V8::sub(xa, xb);
            __m512d dj_sin = V8::mul(dj, V8::set1(pl.sin_j[je]));
            x1_acc = V8::fmadd(dj, V8::set1(pl.cos2_j[je]), x1_acc);
            V8::store(zr + (je >> 1) * 8, V8::sub(sj, dj_sin));
            V8::store(zr + ((M - je) >> 1) * 8, V8::add(sj, dj_sin));
        }
    }

    // 89 DFTs of length 11 along stride 89
    for (int n2 = 0; n2 < 89; ++n2) dft11<-1>(zr + n2 * 8, zi + n2 * 8, 89);

    // Twiddle W_979^(k1 * n2) into tr, ti
    std::memcpy(tr, zr, 89 * 8 * sizeof(double));
    std::memcpy(ti, zi, 89 * 8 * sizeof(double));
    for (int k1 = 1; k1 < 11; ++k1) {
        int base = k1 * 89;
        V8::store(tr + base * 8, V8::load(zr + base * 8));
        V8::store(ti + base * 8, V8::load(zi + base * 8));
        for (int n2 = 1; n2 < 89; ++n2) {
            int idx = base + n2;
            __m512d vr = V8::load(zr + idx * 8);
            __m512d vi = V8::load(zi + idx * 8);
            __m512d wr = V8::set1(pl.tw979_r[idx]);
            __m512d wi = V8::set1(pl.tw979_i[idx]);
            V8::store(tr + idx * 8, V8::fmsub(vr, wr, V8::mul(vi, wi)));
            V8::store(ti + idx * 8, V8::fmadd(vr, wi, V8::mul(vi, wr)));
        }
    }

    // 11 fused Rader-89 DFTs
    for (int k1 = 0; k1 < 11; ++k1) {
        rader89_fused(tr + k1 * 89 * 8, ti + k1 * 89 * 8, zr, zi, k1, pl);
    }

    // Unpack r2c + DCT-I recurrence
    const __m512d half = V8::set1(0.5);
    const __m512d two = V8::set1(2.0);
    __m512d z0r = V8::load(zr);
    __m512d z0i = V8::load(zi);
    V8::store(tile_out + 0 * 8, V8::add(z0r, z0i));
    V8::store(tile_out + M * 8, V8::sub(z0r, z0i));

    __m512d odd_cur = x1_acc;
    V8::store(tile_out + 1 * 8, odd_cur);
    for (int k = 1; k < H; ++k) {
        __m512d zkr = V8::load(zr + k * 8), zki = V8::load(zi + k * 8);
        __m512d zmr = V8::load(zr + (H - k) * 8), zmi = V8::load(zi + (H - k) * 8);
        __m512d er = V8::mul(half, V8::add(zkr, zmr));
        __m512d ei = V8::mul(half, V8::sub(zki, zmi));
        __m512d or_ = V8::mul(half, V8::add(zki, zmi));
        __m512d oi_ = V8::mul(half, V8::sub(zmr, zkr));
        __m512d wc = V8::set1(pl.r2c_cos[k]);
        __m512d ws = V8::set1(pl.r2c_sin[k]);
        __m512d yr = V8::add(er, V8::fmsub(or_, wc, V8::mul(oi_, ws)));
        __m512d yi = V8::add(ei, V8::fmadd(or_, ws, V8::mul(oi_, wc)));
        V8::store(tile_out + (2 * k) * 8, yr);
        odd_cur = V8::fnmadd(two, yi, odd_cur);
        V8::store(tile_out + (2 * k + 1) * 8, odd_cur);
    }
}

static inline void pack_8rows_avx512(const double* __restrict__ src, int r0, int cnt, int N,
                                     double* __restrict__ tin) {
    if (cnt == 8) {
        int c = 0;
        for (; c + 8 <= N; c += 8) {
            transpose_8x8_pd(src + (size_t)r0 * N + c, N, tin + c * 8);
        }
        for (; c < N; ++c) {
            for (int b = 0; b < 8; ++b) tin[c * 8 + b] = src[(size_t)(r0 + b) * N + c];
        }
    } else {
        for (int c = 0; c < N; ++c) {
            for (int b = 0; b < cnt; ++b) tin[c * 8 + b] = src[(size_t)(r0 + b) * N + c];
            for (int b = cnt; b < 8; ++b) tin[c * 8 + b] = 0.0;
        }
    }
}

static PyObject* dct1_1959_f64(PyObject* self, PyObject* args) {
    PyObject* x_obj;
    if (!PyArg_ParseTuple(args, "O", &x_obj)) return NULL;
    PyArrayObject* arr = (PyArrayObject*)PyArray_FROM_OTF(x_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    if (!arr) return NULL;
    if (PyArray_NDIM(arr) != 2 || PyArray_DIM(arr, 0) != 1959 || PyArray_DIM(arr, 1) != 1959) {
        Py_DECREF(arr);
        Py_RETURN_NONE;
    }
    g_plan.ensure_init();
    constexpr int N = 1959;
    if (g_mid.size() < (size_t)N * N) g_mid.resize((size_t)N * N);

    const double* __restrict__ src = (const double*)PyArray_DATA(arr);
    double* __restrict__ mid = g_mid.data();

    alignas(64) double tin[N * 8], tout[N * 8];

    // Pass 1: rows -> transposed mid
    for (int r0 = 0; r0 < N; r0 += 8) {
        int cnt = std::min(8, N - r0);
        pack_8rows_avx512(src, r0, cnt, N, tin);
        dct1_1959_batch8(tin, tout, g_plan);
        if (cnt == 8) {
            for (int c = 0; c < N; ++c) {
                _mm512_storeu_pd(mid + (size_t)c * N + r0, _mm512_loadu_pd(tout + c * 8));
            }
        } else {
            for (int c = 0; c < N; ++c) {
                std::memcpy(mid + (size_t)c * N + r0, tout + c * 8, (size_t)cnt * sizeof(double));
            }
        }
    }
    Py_DECREF(arr);

    npy_intp dims[2] = {N, N};
    PyArrayObject* out = (PyArrayObject*)PyArray_SimpleNew(2, dims, NPY_DOUBLE);
    if (!out) return NULL;
    double* __restrict__ dst_out = (double*)PyArray_DATA(out);

    // Pass 2: cols (rows of mid) -> transposed dst_out
    for (int c0 = 0; c0 < N; c0 += 8) {
        int cnt = std::min(8, N - c0);
        pack_8rows_avx512(mid, c0, cnt, N, tin);
        dct1_1959_batch8(tin, tout, g_plan);
        if (cnt == 8) {
            for (int r = 0; r < N; ++r) {
                _mm512_storeu_pd(dst_out + (size_t)r * N + c0, _mm512_loadu_pd(tout + r * 8));
            }
        } else {
            for (int r = 0; r < N; ++r) {
                std::memcpy(dst_out + (size_t)r * N + c0, tout + r * 8, (size_t)cnt * sizeof(double));
            }
        }
    }
    return (PyObject*)out;
}

static PyMethodDef Methods[] = {
    {"dct1_1959_f64", dct1_1959_f64, METH_VARARGS, "Fused AVX-512 8-wide float64 2D DCT-I."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_dct_type_I_ext",
    NULL,
    -1,
    Methods
};

PyMODINIT_FUNC PyInit__dct_type_I_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
