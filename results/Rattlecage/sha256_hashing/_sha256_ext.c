#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

// Software-pipelined Zen 4 hardware SHA-NI implementation of SHA-256
static const uint32_t SHA256_K[64] __attribute__((aligned(64))) = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static void sha256_compress_shani(uint32_t state[8], const uint8_t* __restrict data, size_t nblocks) {
    if (nblocks == 0) return;

    const __m128i SHUF_MASK = _mm_set_epi64x(0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL);
    const __m128i K0  = _mm_load_si128((const __m128i*)&SHA256_K[0]);
    const __m128i K4  = _mm_load_si128((const __m128i*)&SHA256_K[4]);
    const __m128i K8  = _mm_load_si128((const __m128i*)&SHA256_K[8]);
    const __m128i K12 = _mm_load_si128((const __m128i*)&SHA256_K[12]);

    __m128i tmp0 = _mm_loadu_si128((const __m128i*)&state[0]);
    __m128i tmp1 = _mm_loadu_si128((const __m128i*)&state[4]);
    tmp0 = _mm_shuffle_epi32(tmp0, 0xB1);
    tmp1 = _mm_shuffle_epi32(tmp1, 0x1B);
    __m128i state0 = _mm_alignr_epi8(tmp0, tmp1, 8);
    __m128i state1 = _mm_blend_epi16(tmp1, tmp0, 0xF0);

    // Preload block 0 message words
    __m128i msg0 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(data +  0)), SHUF_MASK);
    __m128i msg1 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(data + 16)), SHUF_MASK);
    __m128i msg2 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(data + 32)), SHUF_MASK);
    __m128i msg3 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(data + 48)), SHUF_MASK);
    __m128i next_m0 = msg0, next_m1 = msg1, next_m2 = msg2, next_m3 = msg3;
    data += 64;

    while (nblocks--) {
        __m128i abef_save = state0;
        __m128i cdgh_save = state1;
        __m128i msg, tmp;

        // Rounds 0-3
        msg = _mm_add_epi32(msg0, K0);
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        // Rounds 4-7
        msg = _mm_add_epi32(msg1, K4);
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg0 = _mm_sha256msg1_epu32(msg0, msg1);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        // Rounds 8-11
        msg = _mm_add_epi32(msg2, K8);
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg1 = _mm_sha256msg1_epu32(msg1, msg2);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        // Rounds 12-15
        msg = _mm_add_epi32(msg3, K12);
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg3, msg2, 4);
        msg0 = _mm_add_epi32(msg0, tmp);
        msg0 = _mm_sha256msg2_epu32(msg0, msg3);
        msg2 = _mm_sha256msg1_epu32(msg2, msg3);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        #define ROUND4(M0, M1, M2, M3, KIDX) do { \
            msg = _mm_add_epi32(M0, _mm_load_si128((const __m128i*)&SHA256_K[KIDX])); \
            state1 = _mm_sha256rnds2_epu32(state1, state0, msg); \
            tmp = _mm_alignr_epi8(M0, M3, 4); \
            M1 = _mm_add_epi32(M1, tmp); \
            M1 = _mm_sha256msg2_epu32(M1, M0); \
            M3 = _mm_sha256msg1_epu32(M3, M0); \
            msg = _mm_shuffle_epi32(msg, 0x0E); \
            state0 = _mm_sha256rnds2_epu32(state0, state1, msg); \
        } while (0)

        ROUND4(msg0, msg1, msg2, msg3, 16);
        ROUND4(msg1, msg2, msg3, msg0, 20);
        ROUND4(msg2, msg3, msg0, msg1, 24);
        ROUND4(msg3, msg0, msg1, msg2, 28);
        ROUND4(msg0, msg1, msg2, msg3, 32);
        ROUND4(msg1, msg2, msg3, msg0, 36);
        ROUND4(msg2, msg3, msg0, msg1, 40);
        ROUND4(msg3, msg0, msg1, msg2, 44);
        ROUND4(msg0, msg1, msg2, msg3, 48);
        #undef ROUND4

        // Rounds 52-55: overlap prefetch and next block loads while msg units go idle!
        msg = _mm_add_epi32(msg1, _mm_load_si128((const __m128i*)&SHA256_K[52]));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg1, msg0, 4);
        msg2 = _mm_add_epi32(msg2, tmp);
        msg2 = _mm_sha256msg2_epu32(msg2, msg1);
        if (__builtin_expect(nblocks != 0, 1)) {
            _mm_prefetch((const char*)(data + 1024), _MM_HINT_T0);
            next_m0 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(data +  0)), SHUF_MASK);
            next_m1 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(data + 16)), SHUF_MASK);
        }
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        // Rounds 56-59
        msg = _mm_add_epi32(msg2, _mm_load_si128((const __m128i*)&SHA256_K[56]));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg2, msg1, 4);
        msg3 = _mm_add_epi32(msg3, tmp);
        msg3 = _mm_sha256msg2_epu32(msg3, msg2);
        if (__builtin_expect(nblocks != 0, 1)) {
            next_m2 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(data + 32)), SHUF_MASK);
            next_m3 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(data + 48)), SHUF_MASK);
            data += 64;
        }
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        // Rounds 60-63
        msg = _mm_add_epi32(msg3, _mm_load_si128((const __m128i*)&SHA256_K[60]));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        state0 = _mm_add_epi32(state0, abef_save);
        state1 = _mm_add_epi32(state1, cdgh_save);
        msg0 = next_m0; msg1 = next_m1; msg2 = next_m2; msg3 = next_m3;
    }

    tmp0 = _mm_shuffle_epi32(state0, 0x1B);
    tmp1 = _mm_shuffle_epi32(state1, 0xB1);
    __m128i out0 = _mm_blend_epi16(tmp0, tmp1, 0xF0);
    __m128i out1 = _mm_alignr_epi8(tmp1, tmp0, 8);
    _mm_storeu_si128((__m128i*)&state[0], out0);
    _mm_storeu_si128((__m128i*)&state[4], out1);
}

static void sha256_compute(const uint8_t* data, size_t len, uint8_t digest[32]) {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };

    size_t full_blocks = len >> 6;
    if (full_blocks > 0) {
        sha256_compress_shani(state, data, full_blocks);
    }

    uint8_t tail[128];
    size_t rem = len & 63;
    if (rem > 0) memcpy(tail, data + (full_blocks << 6), rem);
    tail[rem] = 0x80;
    size_t pad_blocks = (rem < 56) ? 1 : 2;
    size_t pad_len = pad_blocks * 64;
    memset(tail + rem + 1, 0, pad_len - rem - 1 - 8);

    uint64_t bit_len = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; ++i) {
        tail[pad_len - 1 - i] = (uint8_t)(bit_len >> (8 * i));
    }
    sha256_compress_shani(state, tail, pad_blocks);

    for (int i = 0; i < 8; ++i) {
        uint32_t v = __builtin_bswap32(state[i]);
        memcpy(digest + 4 * i, &v, 4);
    }
}

static PyObject* hash_bytes(PyObject* self, PyObject* arg) {
    const uint8_t* data = NULL;
    size_t len = 0;
    Py_buffer view;
    int got_buf = 0;

    if (PyBytes_CheckExact(arg)) {
        data = (const uint8_t*)PyBytes_AS_STRING(arg);
        len = (size_t)PyBytes_GET_SIZE(arg);
    } else {
        if (PyObject_GetBuffer(arg, &view, PyBUF_SIMPLE) != 0) return NULL;
        data = (const uint8_t*)view.buf;
        len = (size_t)view.len;
        got_buf = 1;
    }

    uint8_t digest[32];
    sha256_compute(data, len, digest);

    if (got_buf) PyBuffer_Release(&view);
    return PyBytes_FromStringAndSize((const char*)digest, 32);
}

static PyMethodDef methods[] = {
    {"hash_bytes", hash_bytes, METH_O, "Software-pipelined Zen 4 SHA-NI SHA-256"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_sha256_ext", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__sha256_ext(void) {
    return PyModule_Create(&moduledef);
}
