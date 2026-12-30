#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <immintrin.h>
#include <gmp.h>

using u64 = uint64_t;
using u128 = unsigned __int128;

static inline u64 gcd64(u64 a, u64 b) {
    if (!a) return b;
    if (!b) return a;
    int shift = __builtin_ctzll(a | b);
    a >>= __builtin_ctzll(a);
    do {
        b >>= __builtin_ctzll(b);
        if (a > b) { u64 t = a; a = b; b = t; }
        b -= a;
    } while (b);
    return a << shift;
}

static inline u128 gcd128(u128 a, u128 b) {
    while (b) {
        u128 t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static inline u64 mulmod64(u64 a, u64 b, u64 m) {
    return (u64)(((u128)a * (u128)b) % m);
}

static inline u64 powmod64(u64 a, u64 e, u64 m) {
    u64 r = 1;
    a %= m;
    while (e) {
        if (e & 1) r = mulmod64(r, a, m);
        a = mulmod64(a, a, m);
        e >>= 1;
    }
    return r;
}

static bool is_prime64(u64 n) {
    if (n < 2) return false;
    static const u64 small[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (u64 p : small) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    u64 d = n - 1;
    int s = __builtin_ctzll(d);
    d >>= s;
    static const u64 bases[] = {2, 325, 9375, 28178, 450775, 9780504, 1795265022};
    for (u64 a : bases) {
        if (a % n == 0) continue;
        u64 x = powmod64(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool comp = true;
        for (int r = 1; r < s; ++r) {
            x = mulmod64(x, x, n);
            if (x == n - 1) { comp = false; break; }
        }
        if (comp) return false;
    }
    return true;
}

static inline u64 isqrt128(u128 x) {
    if (x == 0) return 0;
    u64 r = (u64)sqrtl((long double)x);
    if (r == 0) r = 1;
    while (true) {
        u128 nr = ((u128)r + x / (u128)r) >> 1;
        if (nr >= r) break;
        r = (u64)nr;
    }
    while ((u128)(r + 1) * (u128)(r + 1) <= x) ++r;
    while ((u128)r * (u128)r > x) --r;
    return r;
}

static inline u64 isqrt64(u64 x) {
    if (x == 0) return 0;
    u64 r = (u64)sqrt((double)x);
    while ((u128)(r + 1) * (r + 1) <= x) ++r;
    while ((u128)r * r > x) --r;
    return r;
}

static u64 reverse_squfof(u64 N, u128 D, u64 s, u64 P, u64 r) {
    if (r <= 1) return 0;
    u64 b0 = (s - P) / r;
    u64 P_r = b0 * r + P;
    u64 Q_r_prev = r;
    u64 Q_r = (u64)((D - (u128)P_r * (u128)P_r) / r);
    if (!Q_r) return 0;
    u64 P_r_prev;
    for (int j = 0; j < 200000; ++j) {
        u64 spr = s + P_r;
        P_r_prev = P_r;
        u64 Q_r_next;
        if (spr < (Q_r << 1)) {
            P_r = Q_r - P_r;
            Q_r_next = Q_r_prev + (P_r_prev - P_r);
        } else {
            u64 qr = (u64)((double)spr / (double)Q_r);
            P_r = qr * Q_r - P_r;
            Q_r_next = Q_r_prev + qr * (P_r_prev - P_r);
        }
        Q_r_prev = Q_r;
        Q_r = Q_r_next;
        if (P_r == P_r_prev) break;
    }
    u64 g = gcd64(N, P_r);
    if (g > 1 && g < N) return g;
    g = gcd64(N, Q_r_prev);
    if (g > 1 && g < N) return g;
    return 0;
}

// 24-lane (3x AVX-512) Gower-Wagstaff optimal racing SQUFOF for all N < 2^64
// Selects 24 squarefree multipliers k such that k*N == 1 (mod 4) (2x higher form density!),
// saturating Zen 4's out-of-order FP div/sqrt pipelines across 3 independent ZMM registers!
static u64 avx512_squfof16(u64 N) {
    // Squarefree odd multipliers split by residue mod 4:
    // k == 1 (mod 4): {1, 5, 13, 17, 21, 29, 33, 37, 41, 53, 57, 61, 65, 69, 73, 77, 85, 89, 93, 97, 101, 105, 109, 113}
    // k == 3 (mod 4): {3, 7, 11, 15, 19, 23, 31, 35, 39, 43, 47, 51, 55, 59, 67, 71, 79, 83, 87, 91, 95, 103, 107, 111}
    static const u64 m_mod1[24] = {
        1, 5, 21, 33, 105, 65, 77, 85,
        13, 17, 29, 37, 41, 57, 69, 93,
        165, 385, 1155, 53, 61, 73, 89, 97
    };
    static const u64 m_mod3[24] = {
        3, 7, 15, 35, 55, 11, 39, 51,
        19, 23, 31, 43, 47, 59, 67, 71,
        231, 79, 83, 87, 91, 95, 103, 107
    };
    // Pick table so (k * N) % 4 == 1! (If N % 4 == 1 -> k % 4 == 1; if N % 4 == 3 -> k % 4 == 3)
    const u64 *mults = ((N & 3ULL) == 1ULL) ? m_mod1 : m_mod3;

    alignas(64) double s_arr[24], P_arr[24], Q_arr[24], Qp_arr[24];
    u128 D_arr[24];
    u64 su_arr[24];

    for (int m = 0; m < 24; ++m) {
        u128 D = (u128)N * mults[m];
        u64 s = (u64)sqrtl((long double)D);
        while ((u128)(s + 1) * (s + 1) <= D) ++s;
        while ((u128)s * s > D) --s;
        if ((u128)s * s == D) {
            u64 g = gcd64(N, s);
            if (g > 1 && g < N) return g;
            D = (u128)N * (mults[m] + 120);
            s = isqrt128(D);
        }
        D_arr[m] = D;
        su_arr[m] = s;
        s_arr[m] = (double)s;
        P_arr[m] = (double)s;
        Qp_arr[m] = 1.0;
        Q_arr[m] = (double)(u64)(D - (u128)s * s);
    }

    __m512d vs0 = _mm512_load_pd(s_arr);
    __m512d vP0 = _mm512_load_pd(P_arr);
    __m512d vQ0 = _mm512_load_pd(Q_arr);
    __m512d vQp0 = _mm512_load_pd(Qp_arr);

    __m512d vs1 = _mm512_load_pd(s_arr + 8);
    __m512d vP1 = _mm512_load_pd(P_arr + 8);
    __m512d vQ1 = _mm512_load_pd(Q_arr + 8);
    __m512d vQp1 = _mm512_load_pd(Qp_arr + 8);

    __m512d vs2 = _mm512_load_pd(s_arr + 16);
    __m512d vP2 = _mm512_load_pd(P_arr + 16);
    __m512d vQ2 = _mm512_load_pd(Q_arr + 16);
    __m512d vQp2 = _mm512_load_pd(Qp_arr + 16);

    for (int iter = 0; iter < 65536; ++iter) {
        // Odd step -> even index Q_{2k} across 3 ZMM registers (24 multipliers simultaneously!)
        __m512d q0 = _mm512_floor_pd(_mm512_div_pd(_mm512_add_pd(vs0, vP0), vQ0));
        __m512d q1 = _mm512_floor_pd(_mm512_div_pd(_mm512_add_pd(vs1, vP1), vQ1));
        __m512d q2 = _mm512_floor_pd(_mm512_div_pd(_mm512_add_pd(vs2, vP2), vQ2));

        __m512d Pn0 = _mm512_fmsub_pd(q0, vQ0, vP0);
        __m512d Pn1 = _mm512_fmsub_pd(q1, vQ1, vP1);
        __m512d Pn2 = _mm512_fmsub_pd(q2, vQ2, vP2);

        __m512d Qn0 = _mm512_fmadd_pd(q0, _mm512_sub_pd(vP0, Pn0), vQp0);
        __m512d Qn1 = _mm512_fmadd_pd(q1, _mm512_sub_pd(vP1, Pn1), vQp1);
        __m512d Qn2 = _mm512_fmadd_pd(q2, _mm512_sub_pd(vP2, Pn2), vQp2);

        vP0 = Pn0; vQp0 = vQ0; vQ0 = Qn0;
        vP1 = Pn1; vQp1 = vQ1; vQ1 = Qn1;
        vP2 = Pn2; vQp2 = vQ2; vQ2 = Qn2;

        __m512d vr0 = _mm512_roundscale_pd(_mm512_sqrt_pd(vQ0), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m512d vr1 = _mm512_roundscale_pd(_mm512_sqrt_pd(vQ1), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m512d vr2 = _mm512_roundscale_pd(_mm512_sqrt_pd(vQ2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);

        __mmask8 m0 = _mm512_cmp_pd_mask(_mm512_mul_pd(vr0, vr0), vQ0, _CMP_EQ_OQ);
        __mmask8 m1 = _mm512_cmp_pd_mask(_mm512_mul_pd(vr1, vr1), vQ1, _CMP_EQ_OQ);
        __mmask8 m2 = _mm512_cmp_pd_mask(_mm512_mul_pd(vr2, vr2), vQ2, _CMP_EQ_OQ);

        if (__builtin_expect((m0 | m1 | m2) != 0, 0)) {
            if (m0) {
                alignas(64) double curP[8], curR[8];
                _mm512_store_pd(curP, vP0); _mm512_store_pd(curR, vr0);
                while (m0) {
                    int lane = __builtin_ctz(m0); m0 &= m0 - 1;
                    u64 g = reverse_squfof(N, D_arr[lane], su_arr[lane], (u64)curP[lane], (u64)curR[lane]);
                    if (g) return g;
                }
            }
            if (m1) {
                alignas(64) double curP[8], curR[8];
                _mm512_store_pd(curP, vP1); _mm512_store_pd(curR, vr1);
                while (m1) {
                    int lane = __builtin_ctz(m1); m1 &= m1 - 1;
                    u64 g = reverse_squfof(N, D_arr[8 + lane], su_arr[8 + lane], (u64)curP[lane], (u64)curR[lane]);
                    if (g) return g;
                }
            }
            if (m2) {
                alignas(64) double curP[8], curR[8];
                _mm512_store_pd(curP, vP2); _mm512_store_pd(curR, vr2);
                while (m2) {
                    int lane = __builtin_ctz(m2); m2 &= m2 - 1;
                    u64 g = reverse_squfof(N, D_arr[16 + lane], su_arr[16 + lane], (u64)curP[lane], (u64)curR[lane]);
                    if (g) return g;
                }
            }
        }

        // Even step -> odd index Q_{2k+1}
        q0 = _mm512_floor_pd(_mm512_div_pd(_mm512_add_pd(vs0, vP0), vQ0));
        q1 = _mm512_floor_pd(_mm512_div_pd(_mm512_add_pd(vs1, vP1), vQ1));
        q2 = _mm512_floor_pd(_mm512_div_pd(_mm512_add_pd(vs2, vP2), vQ2));

        Pn0 = _mm512_fmsub_pd(q0, vQ0, vP0);
        Pn1 = _mm512_fmsub_pd(q1, vQ1, vP1);
        Pn2 = _mm512_fmsub_pd(q2, vQ2, vP2);

        Qn0 = _mm512_fmadd_pd(q0, _mm512_sub_pd(vP0, Pn0), vQp0);
        Qn1 = _mm512_fmadd_pd(q1, _mm512_sub_pd(vP1, Pn1), vQp1);
        Qn2 = _mm512_fmadd_pd(q2, _mm512_sub_pd(vP2, Pn2), vQp2);

        vP0 = Pn0; vQp0 = vQ0; vQ0 = Qn0;
        vP1 = Pn1; vQp1 = vQ1; vQ1 = Qn1;
        vP2 = Pn2; vQp2 = vQ2; vQ2 = Qn2;
    }
    return 0;
}

// Overflow-safe 64-bit subtractive Montgomery Pollard Rho (valid for all odd N < 2^64)
struct Mont64 {
    u64 n, ninv, r2;
    Mont64(u64 mod) : n(mod) {
        u64 inv = mod;
        for (int i = 0; i < 5; ++i) inv *= 2 - mod * inv;
        ninv = inv;
        u128 r = ((u128)1 << 64) % mod;
        r2 = (u64)((r * r) % mod);
    }
    inline u64 reduce(u128 t) const {
        u64 m = (u64)t * ninv;
        u64 mn_hi = (u64)(((u128)m * n) >> 64);
        u64 t_hi = (u64)(t >> 64);
        return t_hi < mn_hi ? (t_hi - mn_hi + n) : (t_hi - mn_hi);
    }
    inline u64 mul(u64 a, u64 b) const { return reduce((u128)a * b); }
    inline u64 sqr(u64 a) const { return reduce((u128)a * a); }
    inline u64 to_mont(u64 a) const { return mul(a, r2); }
    inline u64 add(u64 a, u64 b) const {
        u64 s = a + b;
        return (s >= n || s < a) ? s - n : s;
    }
};

static u64 pollard_rho64(u64 n) {
    if ((n & 1) == 0) return 2;
    Mont64 M(n);
    u64 one = M.to_mont(1);
    for (u64 cv = 1; cv < 64; ++cv) {
        u64 c = M.to_mont(cv);
        u64 y = M.to_mont(2), x = y, ys = y, q = one;
        u64 r = 1, g = 1;
        const u64 m = 128;
        while (g == 1) {
            x = y;
            for (u64 i = 0; i < r; ++i) y = M.add(M.sqr(y), c);
            u64 k = 0;
            while (k < r && g == 1) {
                ys = y;
                u64 lim = (m < r - k) ? m : (r - k);
                for (u64 i = 0; i < lim; ++i) {
                    y = M.add(M.sqr(y), c);
                    u64 diff = x > y ? x - y : y - x;
                    q = M.mul(q, diff);
                }
                g = gcd64(q, n);
                k += m;
            }
            r <<= 1;
        }
        if (g == n) {
            do {
                ys = M.add(M.sqr(ys), c);
                u64 diff = x > ys ? x - ys : ys - x;
                g = gcd64(diff, n);
            } while (g == 1);
        }
        if (g > 1 && g < n) return g;
    }
    return 0;
}

static u64 squfof_u128(u128 N, u64 k) {
    u128 D = N * (u128)k;
    u64 s = isqrt128(D);
    if ((u128)s * s == D) {
        u64 g = (u64)gcd128(N, (u128)s);
        return (g > 1 && (u128)g < N) ? g : 0;
    }
    u64 P = s, Q_prev = 1, Q = (u64)(D - (u128)s * s);
    if (!Q) return 0;
    for (u64 i = 1; i <= 100000; ++i) {
        u64 q = (s + P) / Q;
        u64 P_next = q * Q - P;
        u64 Q_next = Q_prev + q * (P - P_next);
        P = P_next; Q_prev = Q; Q = Q_next;
        if (i & 1) {
            if ((0x0202021202030213ULL >> (Q & 63)) & 1) {
                u64 r = isqrt64(Q);
                if (r * r == Q && r > 1) {
                    u64 b0 = (s - P) / r;
                    u64 P_r = b0 * r + P;
                    u64 Q_r_prev = r;
                    u64 Q_r = (u64)((D - (u128)P_r * P_r) / r);
                    u64 P_r_prev;
                    for (u64 j = 0; j < 100000; ++j) {
                        u64 qr = (s + P_r) / Q_r;
                        P_r_prev = P_r;
                        P_r = qr * Q_r - P_r;
                        u64 Q_r_next = Q_r_prev + qr * (P_r_prev - P_r);
                        Q_r_prev = Q_r; Q_r = Q_r_next;
                        if (P_r == P_r_prev) break;
                    }
                    u64 g = (u64)gcd128(N, (u128)P_r);
                    if (g > 1 && (u128)g < N) return g;
                    g = (u64)gcd128(N, (u128)Q_r_prev);
                    if (g > 1 && (u128)g < N) return g;
                }
            }
        }
    }
    return 0;
}

static bool factor_u128_semiprime(u128 N, u128 &p_out, u128 &q_out) {
    static const u64 primes[] = {
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
        53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113
    };
    for (u64 p : primes) {
        if (N % p == 0) {
            u128 q = N / p;
            if (q > 1) {
                p_out = (p <= q) ? p : q;
                q_out = (p <= q) ? q : p;
                return true;
            }
        }
    }

    u64 sr = isqrt128(N);
    if ((u128)sr * sr == N) {
        p_out = sr; q_out = sr;
        return true;
    }

    if (N <= (u128)UINT64_MAX) {
        u64 n64 = (u64)N;
        u64 f = avx512_squfof16(n64);
        if (!f) f = pollard_rho64(n64);
        if (f > 1 && f < n64) {
            u64 q = n64 / f;
            p_out = (f <= q) ? f : q;
            q_out = (f <= q) ? q : f;
            return true;
        }
        return false;
    }

    if (N < ((u128)1 << 110)) {
        static const u64 mults[] = {1, 3, 5, 7, 11, 15, 21, 35, 33, 55, 77, 105};
        for (u64 k : mults) {
            u64 f = squfof_u128(N, k);
            if (f > 1 && (u128)f < N) {
                u128 q = N / f;
                p_out = ((u128)f <= q) ? (u128)f : q;
                q_out = ((u128)f <= q) ? q : (u128)f;
                return true;
            }
        }
    }
    return false;
}

static bool gmp_pollard_rho(const mpz_t n, mpz_t factor_out) {
    if (mpz_even_p(n)) { mpz_set_ui(factor_out, 2); return true; }
    mpz_t y, r, q, g, x, ys, diff, c;
    mpz_inits(y, r, q, g, x, ys, diff, c, NULL);
    bool found = false;
    for (unsigned long cv = 1; cv <= 32 && !found; ++cv) {
        mpz_set_ui(c, cv);
        mpz_set_ui(y, 2); mpz_set_ui(r, 1); mpz_set_ui(q, 1); mpz_set_ui(g, 1);
        const unsigned long m = 128;
        unsigned long total_steps = 0;
        while (mpz_cmp_ui(g, 1) == 0 && total_steps < 2000000) {
            mpz_set(x, y);
            unsigned long rv = mpz_get_ui(r);
            for (unsigned long i = 0; i < rv; ++i) {
                mpz_mul(y, y, y); mpz_add(y, y, c); mpz_mod(y, y, n);
            }
            unsigned long k = 0;
            while (k < rv && mpz_cmp_ui(g, 1) == 0) {
                mpz_set(ys, y);
                unsigned long lim = (m < rv - k) ? m : (rv - k);
                for (unsigned long i = 0; i < lim; ++i) {
                    mpz_mul(y, y, y); mpz_add(y, y, c); mpz_mod(y, y, n);
                    mpz_sub(diff, x, y); mpz_abs(diff, diff);
                    mpz_mul(q, q, diff); mpz_mod(q, q, n);
                }
                mpz_gcd(g, q, n);
                k += m; total_steps += lim;
            }
            mpz_mul_2exp(r, r, 1);
        }
        if (mpz_cmp(g, n) == 0) {
            do {
                mpz_mul(ys, ys, ys); mpz_add(ys, ys, c); mpz_mod(ys, ys, n);
                mpz_sub(diff, x, ys); mpz_abs(diff, diff);
                mpz_gcd(g, diff, n);
            } while (mpz_cmp_ui(g, 1) == 0);
        }
        if (mpz_cmp_ui(g, 1) > 0 && mpz_cmp(g, n) < 0) {
            mpz_set(factor_out, g);
            found = true;
        }
    }
    mpz_clears(y, r, q, g, x, ys, diff, c, NULL);
    return found;
}

static PyObject *u128_to_pylong(u128 v) {
    if (v <= (u128)UINT64_MAX) {
        return PyLong_FromUnsignedLongLong((unsigned long long)v);
    }
    unsigned char buf[16];
    for (int i = 0; i < 16; ++i) buf[i] = (unsigned char)((v >> (8 * i)) & 0xFF);
    return _PyLong_FromByteArray(buf, 16, 1, 0);
}

static PyObject *factor_semiprime(PyObject *self, PyObject *args) {
    PyObject *comp_obj;
    if (!PyArg_ParseTuple(args, "O", &comp_obj)) return NULL;

    const char *s = NULL;
    Py_ssize_t slen = 0;
    PyObject *tmp_str = NULL;

    if (PyUnicode_Check(comp_obj)) {
        s = PyUnicode_AsUTF8AndSize(comp_obj, &slen);
        if (!s) return NULL;
    } else if (PyLong_Check(comp_obj)) {
        unsigned long long v = PyLong_AsUnsignedLongLong(comp_obj);
        if (!PyErr_Occurred()) {
            u128 p, q;
            if (factor_u128_semiprime((u128)v, p, q)) {
                PyObject *res = PyTuple_New(2);
                PyTuple_SET_ITEM(res, 0, u128_to_pylong(p));
                PyTuple_SET_ITEM(res, 1, u128_to_pylong(q));
                return res;
            }
        }
        PyErr_Clear();
        tmp_str = PyObject_Str(comp_obj);
        if (!tmp_str) return NULL;
        s = PyUnicode_AsUTF8AndSize(tmp_str, &slen);
    } else {
        tmp_str = PyObject_Str(comp_obj);
        if (!tmp_str) return NULL;
        s = PyUnicode_AsUTF8AndSize(tmp_str, &slen);
    }

    while (slen > 0 && (*s == ' ' || *s == '\t' || *s == '+')) { s++; slen--; }
    while (slen > 0 && (s[slen - 1] == ' ' || s[slen - 1] == '\t')) slen--;

    if (slen > 0 && slen <= 38) {
        u128 val = 0;
        bool ok = true;
        for (Py_ssize_t i = 0; i < slen; ++i) {
            unsigned char c = (unsigned char)s[i];
            if (c < '0' || c > '9') { ok = false; break; }
            val = val * 10 + (c - '0');
        }
        if (ok) {
            Py_XDECREF(tmp_str);
            u128 p, q;
            if (factor_u128_semiprime(val, p, q)) {
                bool p_ok = (p <= (u128)UINT64_MAX) ? is_prime64((u64)p) : true;
                bool q_ok = (q <= (u128)UINT64_MAX) ? is_prime64((u64)q) : true;
                if (p_ok && q_ok) {
                    PyObject *res = PyTuple_New(2);
                    PyTuple_SET_ITEM(res, 0, u128_to_pylong(p));
                    PyTuple_SET_ITEM(res, 1, u128_to_pylong(q));
                    return res;
                }
            }
            Py_RETURN_NONE;
        }
    }

    mpz_t N, f, q;
    mpz_inits(N, f, q, NULL);
    if (mpz_set_str(N, s, 10) != 0) {
        mpz_clears(N, f, q, NULL);
        Py_XDECREF(tmp_str);
        Py_RETURN_NONE;
    }
    Py_XDECREF(tmp_str);

    if (gmp_pollard_rho(N, f)) {
        mpz_divexact(q, N, f);
        if (mpz_cmp(f, q) > 0) mpz_swap(f, q);
        if (mpz_probab_prime_p(f, 25) > 0 && mpz_probab_prime_p(q, 25) > 0) {
            char *sp = mpz_get_str(NULL, 10, f);
            char *sq = mpz_get_str(NULL, 10, q);
            PyObject *pp = PyLong_FromString(sp, NULL, 10);
            PyObject *qq = PyLong_FromString(sq, NULL, 10);
            free(sp); free(sq);
            mpz_clears(N, f, q, NULL);
            PyObject *res = PyTuple_New(2);
            PyTuple_SET_ITEM(res, 0, pp);
            PyTuple_SET_ITEM(res, 1, qq);
            return res;
        }
    }
    mpz_clears(N, f, q, NULL);
    Py_RETURN_NONE;
}

static PyMethodDef FactorMethods[] = {
    {"factor_semiprime", factor_semiprime, METH_VARARGS, "Fast AVX-512 SQUFOF + Montgomery Pollard Rho"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef factormodule = {
    PyModuleDef_HEAD_INIT,
    "_factor_ext",
    NULL,
    -1,
    FactorMethods
};

PyMODINIT_FUNC PyInit__factor_ext(void) {
    return PyModule_Create(&factormodule);
}
