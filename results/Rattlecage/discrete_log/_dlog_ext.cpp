#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <numeric>

using u32 = uint32_t;
using u64 = uint64_t;
using u128 = __uint128_t;
using i128 = __int128_t;

// Montgomery multiplication for odd modulus mod < 2^63
struct Mont64 {
    u64 mod;
    u64 n_inv; // -mod^{-1} mod 2^64
    u64 r2;    // 2^128 mod mod
    u64 one;   // 2^64 mod mod

    explicit Mont64(u64 m) : mod(m) {
        u64 inv = m;
        for (int i = 0; i < 5; ++i) inv *= 2ULL - m * inv;
        n_inv = -inv;
        u64 r = (u64)(((u128)1 << 64) % m);
        one = r;
        r2 = (u64)(((u128)r * r) % m);
    }

    inline u64 reduce(u128 x) const {
        u64 m = (u64)x * n_inv;
        u64 t = (u64)((x + (u128)m * mod) >> 64);
        return t >= mod ? t - mod : t;
    }

    inline u64 to_mont(u64 x) const {
        return reduce((u128)x * r2);
    }

    inline u64 from_mont(u64 x) const {
        return reduce((u128)x);
    }

    inline u64 mul(u64 a, u64 b) const {
        return reduce((u128)a * b);
    }

    inline u64 pow_mont(u64 a_m, u64 e) const {
        u64 res = one;
        while (e > 0) {
            if (e & 1) res = mul(res, a_m);
            a_m = mul(a_m, a_m);
            e >>= 1;
        }
        return res;
    }
};

static inline u64 mul_mod(u64 a, u64 b, u64 m) {
    return (u64)(((u128)a * b) % m);
}

static u64 pow_mod(u64 a, u64 e, u64 m) {
    if (m == 1) return 0;
    if ((m & 1) && m < (1ULL << 63)) {
        Mont64 M(m);
        return M.from_mont(M.pow_mont(M.to_mont(a % m), e));
    }
    u64 res = 1 % m;
    a %= m;
    while (e > 0) {
        if (e & 1) res = mul_mod(res, a, m);
        a = mul_mod(a, a, m);
        e >>= 1;
    }
    return res;
}

static bool is_prime_64(u64 n) {
    if (n < 2) return false;
    static const u64 small[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (u64 p : small) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    u64 d = n - 1;
    int s = 0;
    while ((d & 1) == 0) { d >>= 1; ++s; }

    Mont64 M(n);
    u64 one_m = M.one;
    u64 neg1_m = n - M.one;

    // Deterministic bases for all 64-bit integers
    static const u64 bases[] = {2, 325, 9375, 28178, 450775, 9780504, 1795265022};
    for (u64 a : bases) {
        if (a % n == 0) continue;
        u64 x = M.pow_mont(M.to_mont(a % n), d);
        if (x == one_m || x == neg1_m) continue;
        bool composite = true;
        for (int r = 1; r < s; ++r) {
            x = M.mul(x, x);
            if (x == neg1_m) { composite = false; break; }
        }
        if (composite) return false;
    }
    return true;
}

static inline u64 gcd64(u64 a, u64 b) {
    while (b) {
        u64 t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static u64 pollard_rho_factor(u64 n) {
    if ((n & 1) == 0) return 2;
    Mont64 M(n);
    for (u64 c = 1; ; ++c) {
        u64 c_m = M.to_mont(c % n);
        u64 y = M.to_mont(2 % n);
        u64 r = 1, q = M.one, g = 1;
        u64 x = y, ys = y;
        const u64 m_batch = 128;
        while (g == 1) {
            x = y;
            for (u64 i = 0; i < r; ++i) {
                y = M.mul(y, y) + c_m;
                if (y >= n) y -= n;
            }
            u64 k = 0;
            while (k < r && g == 1) {
                ys = y;
                u64 lim = std::min(m_batch, r - k);
                for (u64 i = 0; i < lim; ++i) {
                    y = M.mul(y, y) + c_m;
                    if (y >= n) y -= n;
                    u64 diff = (x >= y) ? (x - y) : (y - x);
                    q = M.mul(q, diff);
                }
                g = gcd64(M.from_mont(q), n);
                k += lim;
            }
            r <<= 1;
        }
        if (g == n) {
            do {
                ys = M.mul(ys, ys) + c_m;
                if (ys >= n) ys -= n;
                u64 diff = (x >= ys) ? (x - ys) : (ys - x);
                g = gcd64(M.from_mont(diff), n);
            } while (g == 1);
        }
        if (g != n) return g;
    }
}

static void factor_rec(u64 n, std::vector<u64> &facs) {
    if (n <= 1) return;
    if (is_prime_64(n)) {
        facs.push_back(n);
        return;
    }
    u64 d = pollard_rho_factor(n);
    factor_rec(d, facs);
    factor_rec(n / d, facs);
}

static std::vector<std::pair<u64, int>> factorize64(u64 n) {
    std::vector<std::pair<u64, int>> res;
    if (n <= 1) return res;
    // Fast trial division by small primes
    int tz = __builtin_ctzll(n);
    if (tz > 0) {
        res.push_back({2, tz});
        n >>= tz;
    }
    static const u64 small_p[] = {
        3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97,
        101,103,107,109,113,127,131,137,139,149,151,157,163,167,173,179,181,191,193,197,199,
        211,223,227,229,233,239,241,251,257,263,269,271,277,281,283,293,307,311,313,317,331,
        337,347,349,353,359,367,373,379,383,389,397,401,409,419,421,431,433,439,443,449,457,
        461,463,467,479,487,491,499,503,509,521,523,541,547,557,563,569,571,577,587,593,599,
        601,607,613,617,619,631,641,643,647,653,659,661,673,677,683,691,701,709,719,727,733,
        739,743,751,757,761,769,773,787,797,809,811,821,823,827,829,839,853,857,859,863,877,
        881,883,887,907,911,919,929,937,941,947,953,967,971,977,983,991,997
    };
    for (u64 p : small_p) {
        if (p * p > n) break;
        if (n % p == 0) {
            int cnt = 0;
            while (n % p == 0) { n /= p; ++cnt; }
            res.push_back({p, cnt});
        }
    }
    if (n > 1) {
        std::vector<u64> big;
        factor_rec(n, big);
        std::sort(big.begin(), big.end());
        for (size_t i = 0; i < big.size(); ) {
            size_t j = i;
            while (j < big.size() && big[j] == big[i]) ++j;
            res.push_back({big[i], (int)(j - i)});
            i = j;
        }
    }
    return res;
}

static i128 egcd(i128 a, i128 b, i128 &x, i128 &y) {
    if (b == 0) { x = 1; y = 0; return a; }
    i128 x1, y1;
    i128 g = egcd(b, a % b, x1, y1);
    x = y1;
    y = x1 - (a / b) * y1;
    return g;
}

static u64 mod_inv(u64 a, u64 m) {
    i128 x, y;
    egcd((i128)a, (i128)m, x, y);
    x %= (i128)m;
    if (x < 0) x += (i128)m;
    return (u64)x;
}

// Flat open-addressing hash table for BSGS
struct FlatTable {
    static constexpr u64 EMPTY = UINT64_MAX;
    struct Slot {
        u64 key;
        u32 val;
    };
    std::vector<Slot> slots;
    u64 mask = 0;
    int shift = 0;

    void init(u64 m) {
        u64 cap = 16;
        while (cap < m * 2) cap <<= 1;
        slots.assign(cap, {EMPTY, 0});
        mask = cap - 1;
        shift = 64 - __builtin_ctzll(cap);
    }

    inline u64 hash(u64 k) const {
        return (k * 11400714819323198485ULL) >> shift;
    }

    inline void insert(u64 k, u32 v) {
        u64 idx = hash(k);
        while (slots[idx].key != EMPTY) {
            if (slots[idx].key == k) return;
            idx = (idx + 1) & mask;
        }
        slots[idx].key = k;
        slots[idx].val = v;
    }

    inline int64_t find(u64 k) const {
        u64 idx = hash(k);
        while (slots[idx].key != EMPTY) {
            if (slots[idx].key == k) return (int64_t)slots[idx].val;
            idx = (idx + 1) & mask;
        }
        return -1;
    }
};

// Pollard's Rho for prime-order DLP (r-adding walk with 16 multipliers + Brent)
static u64 dlog_rho_prime(const Mont64 &M, u64 g_m, u64 h_m, u64 q) {
    // 16 random-looking steps
    constexpr int R = 16;
    u64 mult_m[R], da[R], db[R];
    u64 rng = 0x9e3779b97f4a7c15ULL ^ q;
    auto next_rng = [&]() -> u64 {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return rng * 2685821657736338717ULL;
    };

    for (int attempt = 0; attempt < 32; ++attempt) {
        for (int i = 0; i < R; ++i) {
            da[i] = next_rng() % q;
            db[i] = next_rng() % q;
            mult_m[i] = M.mul(M.pow_mont(g_m, da[i]), M.pow_mont(h_m, db[i]));
        }
        auto step = [&](u64 &x, u64 &a, u64 &b) {
            int s = (int)(x & (R - 1));
            x = M.mul(x, mult_m[s]);
            a += da[s]; if (a >= q) a -= q;
            b += db[s]; if (b >= q) b -= q;
        };

        u64 a0 = next_rng() % q, b0 = next_rng() % q;
        u64 x1 = M.mul(M.pow_mont(g_m, a0), M.pow_mont(h_m, b0));
        u64 a1 = a0, b1 = b0;
        u64 x2 = x1, a2 = a1, b2 = b1;

        // Brent's cycle detection
        u64 power = 1, lam = 0;
        while (true) {
            if (power == lam) {
                x1 = x2; a1 = a2; b1 = b2;
                power <<= 1;
                lam = 0;
            }
            step(x2, a2, b2);
            ++lam;
            if (x1 == x2) break;
        }

        u64 db_diff = (b1 >= b2) ? (b1 - b2) : (q - (b2 - b1));
        if (db_diff == 0) continue;
        u64 da_diff = (a2 >= a1) ? (a2 - a1) : (q - (a1 - a2));
        // da_diff = d * db_diff (mod q) -> d = da_diff * inv(db_diff) mod q
        u64 d = mul_mod(da_diff, mod_inv(db_diff, q), q);
        if (M.pow_mont(g_m, d) == h_m) return d;
    }
    return UINT64_MAX;
}

static FlatTable g_bsgs_table;

// Solve g_m^x = h_m (mod p) where order of g is q^e (q prime)
static u64 solve_prime_power(const Mont64 &M, u64 g_m, u64 h_m, u64 q, int e) {
    // g0 = g^(q^(e-1)) has order q
    u64 qe = 1;
    for (int i = 0; i < e; ++i) qe *= q;
    u64 q_em1 = qe / q;
    u64 g0_m = M.pow_mont(g_m, q_em1);

    // Precompute BSGS table for g0 if using BSGS
    bool use_bsgs = (q > 64 && q <= (1ULL << 38)); // sqrt(2^38) = 524288 -> 16MB table
    u64 m = 0;
    u64 factor_m = 0;
    if (use_bsgs) {
        m = (u64)std::ceil(std::sqrt((double)q));
        if (m * m < q) ++m;
        g_bsgs_table.init(m);
        u64 cur = M.one;
        for (u64 j = 0; j < m; ++j) {
            g_bsgs_table.insert(cur, (u32)j);
            cur = M.mul(cur, g0_m);
        }
        // factor = g0^(-m) = g0^(q - m)
        factor_m = M.pow_mont(g0_m, q - (m % q));
    }

    auto solve_digit = [&](u64 target_m) -> u64 {
        if (target_m == M.one) return 0;
        if (q <= 64) {
            u64 cur = M.one;
            for (u64 d = 0; d < q; ++d) {
                if (cur == target_m) return d;
                cur = M.mul(cur, g0_m);
            }
            return UINT64_MAX;
        }
        if (use_bsgs) {
            u64 gamma = target_m;
            for (u64 i = 0; i <= m; ++i) {
                int64_t j = g_bsgs_table.find(gamma);
                if (j >= 0) {
                    u64 ans = i * m + (u64)j;
                    if (ans < q) return ans;
                }
                gamma = M.mul(gamma, factor_m);
            }
            return UINT64_MAX;
        }
        return dlog_rho_prime(M, g0_m, target_m, q);
    };

    // Inverse of g_m in subgroup: g_m^(qe - 1)
    u64 g_inv_m = M.pow_mont(g_m, qe - 1);

    u64 x = 0;
    u64 q_pow = 1;
    u64 rem_exp = q_em1;
    u64 h_cur = h_m;

    for (int k = 0; k < e; ++k) {
        u64 target_m = M.pow_mont(h_cur, rem_exp);
        u64 dk = solve_digit(target_m);
        if (dk == UINT64_MAX) return UINT64_MAX;
        if (dk != 0) {
            x += dk * q_pow;
            if (k + 1 < e) {
                h_cur = M.mul(h_cur, M.pow_mont(g_inv_m, dk * q_pow));
            }
        }
        q_pow *= q;
        rem_exp /= q;
    }
    return x;
}

static int64_t discrete_log_u64(u64 p, u64 g, u64 h) {
    g %= p;
    h %= p;
    if (h == 1) return 0;
    if (h == g) return 1;
    if (p == 2) return (h == 1) ? 0 : -1;

    Mont64 M(p);
    u64 g_m = M.to_mont(g);
    u64 h_m = M.to_mont(h);

    auto facs = factorize64(p - 1);
    u64 ord = p - 1;
    std::vector<std::pair<u64, int>> ord_facs;
    for (auto &[q, e] : facs) {
        int e_act = e;
        while (e_act > 0 && M.pow_mont(g_m, ord / q) == M.one) {
            ord /= q;
            --e_act;
        }
        if (e_act > 0) ord_facs.push_back({q, e_act});
    }

    // Sort factors ascending so smallest are done first
    std::sort(ord_facs.begin(), ord_facs.end());

    u64 x_crt = 0;
    u64 m_crt = 1;

    for (auto &[q, e] : ord_facs) {
        u64 qe = 1;
        for (int i = 0; i < e; ++i) qe *= q;
        u64 co = ord / qe;
        u64 gi_m = M.pow_mont(g_m, co);
        u64 hi_m = M.pow_mont(h_m, co);
        u64 xi = solve_prime_power(M, gi_m, hi_m, q, e);
        if (xi == UINT64_MAX) return -1;

        // CRT combine: x = x_crt (mod m_crt), x = xi (mod qe)
        u64 diff = (xi >= x_crt % qe) ? (xi - x_crt % qe) : (qe - (x_crt % qe - xi));
        u64 inv = mod_inv(m_crt % qe, qe);
        u64 k = mul_mod(diff, inv, qe);
        x_crt = x_crt + m_crt * k;
        m_crt *= qe;
    }

    // Verify
    if (M.pow_mont(g_m, x_crt) != h_m) return -1;
    return (int64_t)x_crt;
}

static PyObject *py_discrete_log_64(PyObject *self, PyObject *args) {
    unsigned long long p, g, h;
    if (!PyArg_ParseTuple(args, "KKK", &p, &g, &h)) return NULL;
    if (p >= (1ULL << 63)) {
        Py_RETURN_NONE;
    }
    int64_t ans = discrete_log_u64((u64)p, (u64)g, (u64)h);
    if (ans < 0) Py_RETURN_NONE;
    return PyLong_FromUnsignedLongLong((unsigned long long)ans);
}

static PyMethodDef DlogMethods[] = {
    {"discrete_log_64", py_discrete_log_64, METH_VARARGS, "Fast 64-bit Pohlig-Hellman + BSGS/Rho discrete log."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef dlogmodule = {
    PyModuleDef_HEAD_INIT,
    "_dlog_ext",
    NULL,
    -1,
    DlogMethods
};

PyMODINIT_FUNC PyInit__dlog_ext(void) {
    return PyModule_Create(&dlogmodule);
}
