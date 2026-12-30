#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <openssl/evp.h>
#include <omp.h>
#include <sys/mman.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

typedef uint64_t u64;
typedef unsigned __int128 u128;

static EVP_CIPHER_CTX *g_ctx = NULL;
static const EVP_CIPHER *g_aead_cipher = NULL;
static const EVP_CIPHER *g_chacha_cipher = NULL;
static PyObject *g_key_ct = NULL;
static PyObject *g_key_tag = NULL;

static const u64 M44 = (1ULL << 44) - 1ULL;
static const u64 M42 = (1ULL << 42) - 1ULL;

typedef struct { u64 l0, l1, l2; } Poly;

static inline u64 load_le64(const unsigned char *p) { u64 v; memcpy(&v, p, 8); return v; }
static inline void store_le64(unsigned char *p, u64 v) { memcpy(p, &v, 8); }

static inline Poly poly_from_block16(const unsigned char *b) {
    u64 lo = load_le64(b), hi = load_le64(b + 8);
    Poly m;
    m.l0 = lo & M44;
    m.l1 = ((lo >> 44) | (hi << 20)) & M44;
    m.l2 = (hi >> 24) | (1ULL << 40);
    return m;
}

static inline Poly poly_from_key_r(const unsigned char *r) {
    unsigned char rc[16];
    memcpy(rc, r, 16);
    rc[3] &= 15; rc[7] &= 15; rc[11] &= 15; rc[15] &= 15;
    rc[4] &= 252; rc[8] &= 252; rc[12] &= 252;
    u64 lo = load_le64(rc), hi = load_le64(rc + 8);
    Poly p;
    p.l0 = lo & M44;
    p.l1 = ((lo >> 44) | (hi << 20)) & M44;
    p.l2 = (hi >> 24) & M42;
    return p;
}

static inline Poly poly_add(Poly a, Poly b) {
    Poly r = {a.l0 + b.l0, a.l1 + b.l1, a.l2 + b.l2};
    return r;
}

static inline Poly poly_mul(Poly a, Poly b) {
    u64 b1_20 = b.l1 * 20ULL, b2_20 = b.l2 * 20ULL;
    u128 d0 = (u128)a.l0 * b.l0 + (u128)a.l1 * b2_20 + (u128)a.l2 * b1_20;
    u128 d1 = (u128)a.l0 * b.l1 + (u128)a.l1 * b.l0  + (u128)a.l2 * b2_20;
    u128 d2 = (u128)a.l0 * b.l2 + (u128)a.l1 * b.l1  + (u128)a.l2 * b.l0;
    u64 c; Poly h;
    c = (u64)(d0 >> 44); h.l0 = (u64)d0 & M44;
    d1 += c; c = (u64)(d1 >> 44); h.l1 = (u64)d1 & M44;
    d2 += c; c = (u64)(d2 >> 42); h.l2 = (u64)d2 & M42;
    h.l0 += c * 5ULL; c = h.l0 >> 44; h.l0 &= M44; h.l1 += c;
    return h;
}

static Poly poly_pow(Poly base, u64 exp) {
    Poly res = {1, 0, 0};
    while (exp > 0) {
        if (exp & 1ULL) res = poly_mul(res, base);
        base = poly_mul(base, base);
        exp >>= 1;
    }
    return res;
}

static Poly poly_update_blocks(Poly h, const unsigned char *data, size_t nblocks,
                               Poly r1, Poly r2, Poly r3, Poly r4) {
    u64 r1_1_20 = r1.l1 * 20ULL, r1_2_20 = r1.l2 * 20ULL;
    u64 r2_1_20 = r2.l1 * 20ULL, r2_2_20 = r2.l2 * 20ULL;
    u64 r3_1_20 = r3.l1 * 20ULL, r3_2_20 = r3.l2 * 20ULL;
    u64 r4_1_20 = r4.l1 * 20ULL, r4_2_20 = r4.l2 * 20ULL;
    size_t i = 0;
    for (; i + 4 <= nblocks; i += 4) {
        Poly m0 = poly_from_block16(data + (i + 0) * 16);
        Poly m1 = poly_from_block16(data + (i + 1) * 16);
        Poly m2 = poly_from_block16(data + (i + 2) * 16);
        Poly m3 = poly_from_block16(data + (i + 3) * 16);
        u64 a0 = h.l0 + m0.l0, a1 = h.l1 + m0.l1, a2 = h.l2 + m0.l2;
        u128 d0 = (u128)a0    * r4.l0 + (u128)a1    * r4_2_20 + (u128)a2    * r4_1_20
                + (u128)m1.l0 * r3.l0 + (u128)m1.l1 * r3_2_20 + (u128)m1.l2 * r3_1_20
                + (u128)m2.l0 * r2.l0 + (u128)m2.l1 * r2_2_20 + (u128)m2.l2 * r2_1_20
                + (u128)m3.l0 * r1.l0 + (u128)m3.l1 * r1_2_20 + (u128)m3.l2 * r1_1_20;
        u128 d1 = (u128)a0    * r4.l1 + (u128)a1    * r4.l0   + (u128)a2    * r4_2_20
                + (u128)m1.l0 * r3.l1 + (u128)m1.l1 * r3.l0   + (u128)m1.l2 * r3_2_20
                + (u128)m2.l0 * r2.l1 + (u128)m2.l1 * r2.l0   + (u128)m2.l2 * r2_2_20
                + (u128)m3.l0 * r1.l1 + (u128)m3.l1 * r1.l0   + (u128)m3.l2 * r1_2_20;
        u128 d2 = (u128)a0    * r4.l2 + (u128)a1    * r4.l1   + (u128)a2    * r4.l0
                + (u128)m1.l0 * r3.l2 + (u128)m1.l1 * r3.l1   + (u128)m1.l2 * r3.l0
                + (u128)m2.l0 * r2.l2 + (u128)m2.l1 * r2.l1   + (u128)m2.l2 * r2.l0
                + (u128)m3.l0 * r1.l2 + (u128)m3.l1 * r1.l1   + (u128)m3.l2 * r1.l0;
        u64 c;
        c = (u64)(d0 >> 44); h.l0 = (u64)d0 & M44;
        d1 += c; c = (u64)(d1 >> 44); h.l1 = (u64)d1 & M44;
        d2 += c; c = (u64)(d2 >> 42); h.l2 = (u64)d2 & M42;
        h.l0 += c * 5ULL; c = h.l0 >> 44; h.l0 &= M44; h.l1 += c;
    }
    for (; i < nblocks; ++i) {
        Poly m = poly_from_block16(data + i * 16);
        h = poly_mul(poly_add(h, m), r1);
    }
    return h;
}

static void poly_finish(Poly h, const unsigned char *s_bytes, unsigned char *tag_out) {
    u64 c;
    c = h.l1 >> 44; h.l1 &= M44;
    h.l2 += c; c = h.l2 >> 42; h.l2 &= M42;
    h.l0 += c * 5ULL; c = h.l0 >> 44; h.l0 &= M44;
    h.l1 += c; c = h.l1 >> 44; h.l1 &= M44;
    h.l2 += c; c = h.l2 >> 42; h.l2 &= M42;
    h.l0 += c * 5ULL; c = h.l0 >> 44; h.l0 &= M44; h.l1 += c;

    u64 g0 = h.l0 + 5ULL; c = g0 >> 44; g0 &= M44;
    u64 g1 = h.l1 + c;    c = g1 >> 44; g1 &= M44;
    u64 g2 = h.l2 + c - (1ULL << 42);
    u64 mask = (g2 >> 63) - 1ULL;
    g0 &= mask; g1 &= mask; g2 &= mask; mask = ~mask;
    h.l0 = (h.l0 & mask) | g0; h.l1 = (h.l1 & mask) | g1; h.l2 = (h.l2 & mask) | g2;

    u64 lo = h.l0 | (h.l1 << 44);
    u64 hi = (h.l1 >> 20) | (h.l2 << 24);
    u64 s0 = load_le64(s_bytes), s1 = load_le64(s_bytes + 8);
    u128 f0 = (u128)lo + s0;
    u64 f1 = hi + s1 + (u64)(f0 >> 64);
    store_le64(tag_out, (u64)f0);
    store_le64(tag_out + 8, f1);
}

static int encrypt_parallel_aead(const unsigned char *key, const unsigned char *nonce,
                                 const unsigned char *pt, size_t pt_len,
                                 const unsigned char *aad, size_t aad_len,
                                 unsigned char *ct, unsigned char *tag, int n_threads) {
    unsigned char poly_key[64];
    unsigned char zeros[64] = {0};
    unsigned char iv0[16] = {0};
    memcpy(iv0 + 4, nonce, 12);

    EVP_CIPHER_CTX *kctx = EVP_CIPHER_CTX_new();
    if (!kctx) return 0;
    int outl = 0;
    int ok = EVP_EncryptInit_ex(kctx, g_chacha_cipher, NULL, key, iv0) == 1
          && EVP_EncryptUpdate(kctx, poly_key, &outl, zeros, 64) == 1;
    EVP_CIPHER_CTX_free(kctx);
    if (!ok) return 0;

    Poly r1 = poly_from_key_r(poly_key);
    Poly r2 = poly_mul(r1, r1);
    Poly r3 = poly_mul(r2, r1);
    Poly r4 = poly_mul(r2, r2);

    size_t total_64 = pt_len / 64;
    size_t blocks_per_thread = (total_64 + (size_t)n_threads - 1) / (size_t)n_threads;

    Poly chunk_h[16];
    u64 chunk_pblocks[16];
    int thread_ok = 1;

    #pragma omp parallel num_threads(n_threads) reduction(&:thread_ok)
    {
        int tid = omp_get_thread_num();
        size_t b_start = (size_t)tid * blocks_per_thread;
        size_t b_end = b_start + blocks_per_thread;
        if (b_start > total_64) b_start = total_64;
        if (b_end > total_64) b_end = total_64;
        size_t byte_start = b_start * 64;
        size_t byte_end = (tid == n_threads - 1) ? pt_len : (b_end * 64);
        size_t len = (byte_end > byte_start) ? (byte_end - byte_start) : 0;

        Poly h = {0, 0, 0};
        u64 pblocks = 0;
        if (len > 0) {
            EVP_CIPHER_CTX *tctx = EVP_CIPHER_CTX_new();
            if (!tctx) { thread_ok = 0; }
            else {
                unsigned char iv[16];
                uint32_t ctr = (uint32_t)(1 + b_start);
                iv[0] = (unsigned char)(ctr & 0xFF);
                iv[1] = (unsigned char)((ctr >> 8) & 0xFF);
                iv[2] = (unsigned char)((ctr >> 16) & 0xFF);
                iv[3] = (unsigned char)((ctr >> 24) & 0xFF);
                memcpy(iv + 4, nonce, 12);
                if (EVP_EncryptInit_ex(tctx, g_chacha_cipher, NULL, key, iv) != 1) {
                    thread_ok = 0;
                } else {
                    const size_t TILE = 65536;
                    size_t pos = 0;
                    while (pos < len) {
                        size_t cur = (len - pos > TILE) ? TILE : (len - pos);
                        int ol = 0;
                        if (EVP_EncryptUpdate(tctx, ct + byte_start + pos, &ol,
                                              pt + byte_start + pos, (int)cur) != 1) {
                            thread_ok = 0; break;
                        }
                        size_t full16 = cur / 16;
                        if (full16 > 0) {
                            h = poly_update_blocks(h, ct + byte_start + pos, full16, r1, r2, r3, r4);
                            pblocks += full16;
                        }
                        size_t rem = cur % 16;
                        if (rem > 0) {
                            unsigned char pad[16] = {0};
                            memcpy(pad, ct + byte_start + pos + full16 * 16, rem);
                            h = poly_update_blocks(h, pad, 1, r1, r2, r3, r4);
                            pblocks += 1;
                        }
                        pos += cur;
                    }
                }
                EVP_CIPHER_CTX_free(tctx);
            }
        }
        chunk_h[tid] = h;
        chunk_pblocks[tid] = pblocks;
    }

    if (!thread_ok) return 0;

    Poly H = {0, 0, 0};
    if (aad_len > 0) {
        size_t full16 = aad_len / 16;
        if (full16 > 0) H = poly_update_blocks(H, aad, full16, r1, r2, r3, r4);
        size_t rem = aad_len % 16;
        if (rem > 0) {
            unsigned char pad[16] = {0};
            memcpy(pad, aad + full16 * 16, rem);
            H = poly_update_blocks(H, pad, 1, r1, r2, r3, r4);
        }
    }
    for (int tid = 0; tid < n_threads; ++tid) {
        if (chunk_pblocks[tid] > 0) {
            Poly rp = poly_pow(r1, chunk_pblocks[tid]);
            H = poly_add(poly_mul(H, rp), chunk_h[tid]);
        }
    }
    unsigned char len_blk[16];
    store_le64(len_blk, (u64)aad_len);
    store_le64(len_blk + 8, (u64)pt_len);
    H = poly_update_blocks(H, len_blk, 1, r1, r2, r3, r4);
    poly_finish(H, poly_key + 16, tag);
    return 1;
}

static PyObject *encrypt_chacha(PyObject *self, PyObject *args) {
    Py_buffer key_buf, nonce_buf, pt_buf, aad_buf;
    if (!PyArg_ParseTuple(args, "y*y*y*y*", &key_buf, &nonce_buf, &pt_buf, &aad_buf)) {
        return NULL;
    }
    if (key_buf.len != 32 || nonce_buf.len != 12) {
        PyBuffer_Release(&key_buf); PyBuffer_Release(&nonce_buf);
        PyBuffer_Release(&pt_buf); PyBuffer_Release(&aad_buf);
        PyErr_SetString(PyExc_ValueError, "Invalid key or nonce size.");
        return NULL;
    }

    Py_ssize_t pt_len = pt_buf.len;
    Py_ssize_t aad_len = aad_buf.len;

    PyObject *ct_obj = PyBytes_FromStringAndSize(NULL, pt_len);
    PyObject *tag_obj = PyBytes_FromStringAndSize(NULL, 16);
    if (!ct_obj || !tag_obj) {
        Py_XDECREF(ct_obj); Py_XDECREF(tag_obj);
        PyBuffer_Release(&key_buf); PyBuffer_Release(&nonce_buf);
        PyBuffer_Release(&pt_buf); PyBuffer_Release(&aad_buf);
        return NULL;
    }

    unsigned char *ct_ptr = (unsigned char *)PyBytes_AS_STRING(ct_obj);
    unsigned char *tag_ptr = (unsigned char *)PyBytes_AS_STRING(tag_obj);
    const unsigned char *key_ptr = (const unsigned char *)key_buf.buf;
    const unsigned char *nonce_ptr = (const unsigned char *)nonce_buf.buf;
    const unsigned char *pt_ptr = (const unsigned char *)pt_buf.buf;
    const unsigned char *aad_ptr = (const unsigned char *)aad_buf.buf;

    // Request Transparent Huge Pages for large output buffers (>= 4 MB) to eliminate 4KB page fault overhead!
    if (pt_len >= 4 * 1024 * 1024) {
        uintptr_t start = ((uintptr_t)ct_ptr + 4095ULL) & ~4095ULL;
        uintptr_t end = ((uintptr_t)(ct_ptr + pt_len)) & ~4095ULL;
        if (end > start) {
            madvise((void *)start, (size_t)(end - start), MADV_HUGEPAGE);
        }
    }

    int n_threads = omp_get_max_threads();
    if (n_threads > 12) n_threads = 12;

    int ok = 1;
    // Only use parallel unstitched path when >1 OpenMP thread is enabled!
    // On 1 thread, OpenSSL 3's stitched AVX-512 EVP_chacha20_poly1305 is optimal!
    if (n_threads > 1 && pt_len >= 262144) {
        ok = encrypt_parallel_aead(key_ptr, nonce_ptr, pt_ptr, (size_t)pt_len,
                                   aad_ptr, (size_t)aad_len, ct_ptr, tag_ptr, n_threads);
    } else {
        int outlen = 0, finlen = 0;
        ok = EVP_EncryptInit_ex(g_ctx, NULL, NULL, key_ptr, nonce_ptr) == 1;
        if (ok && aad_len > 0) ok = EVP_EncryptUpdate(g_ctx, NULL, &outlen, aad_ptr, (int)aad_len) == 1;
        if (ok && pt_len > 0) {
            Py_ssize_t off = 0;
            while (off < pt_len) {
                int chunk = (pt_len - off > (1 << 30)) ? (1 << 30) : (int)(pt_len - off);
                if (EVP_EncryptUpdate(g_ctx, ct_ptr + off, &outlen, pt_ptr + off, chunk) != 1) {
                    ok = 0; break;
                }
                off += chunk;
            }
        }
        if (ok) ok = EVP_EncryptFinal_ex(g_ctx, ct_ptr + pt_len, &finlen) == 1;
        if (ok) ok = EVP_CIPHER_CTX_ctrl(g_ctx, EVP_CTRL_AEAD_GET_TAG, 16, tag_ptr) == 1;
    }

    PyBuffer_Release(&key_buf); PyBuffer_Release(&nonce_buf);
    PyBuffer_Release(&pt_buf); PyBuffer_Release(&aad_buf);

    if (!ok) {
        Py_DECREF(ct_obj); Py_DECREF(tag_obj);
        PyErr_SetString(PyExc_RuntimeError, "ChaCha20-Poly1305 encryption failed");
        return NULL;
    }

    PyObject *res = _PyDict_NewPresized(2);
    PyDict_SetItem(res, g_key_ct, ct_obj);
    PyDict_SetItem(res, g_key_tag, tag_obj);
    Py_DECREF(ct_obj); Py_DECREF(tag_obj);
    return res;
}

static PyMethodDef ChachaMethods[] = {
    {"encrypt_chacha", encrypt_chacha, METH_VARARGS, "Zero-copy THP-accelerated ChaCha20-Poly1305."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef chachamodule = {
    PyModuleDef_HEAD_INIT, "_chacha_ext", NULL, -1, ChachaMethods
};

PyMODINIT_FUNC PyInit__chacha_ext(void) {
    PyObject *m = PyModule_Create(&chachamodule);
    if (!m) return NULL;
    g_key_ct = PyUnicode_InternFromString("ciphertext");
    g_key_tag = PyUnicode_InternFromString("tag");
    g_ctx = EVP_CIPHER_CTX_new();
    g_aead_cipher = EVP_chacha20_poly1305();
    g_chacha_cipher = EVP_chacha20();
    if (g_ctx && g_aead_cipher) EVP_EncryptInit_ex(g_ctx, g_aead_cipher, NULL, NULL, NULL);
    return m;
}
