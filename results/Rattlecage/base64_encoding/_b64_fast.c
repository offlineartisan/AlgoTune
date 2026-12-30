#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <stddef.h>
#include <immintrin.h>
#include <sys/mman.h>

static const char B64_TABLE[64] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

static inline void encode_scalar(const uint8_t *src, size_t len, uint8_t *dst) {
    size_t i = 0, j = 0;
    while (i + 3 <= len) {
        uint32_t v = ((uint32_t)src[i] << 16) | ((uint32_t)src[i + 1] << 8) | (uint32_t)src[i + 2];
        dst[j]     = (uint8_t)B64_TABLE[(v >> 18) & 0x3F];
        dst[j + 1] = (uint8_t)B64_TABLE[(v >> 12) & 0x3F];
        dst[j + 2] = (uint8_t)B64_TABLE[(v >> 6)  & 0x3F];
        dst[j + 3] = (uint8_t)B64_TABLE[v & 0x3F];
        i += 3;
        j += 4;
    }
    size_t rem = len - i;
    if (rem == 1) {
        uint32_t v = (uint32_t)src[i];
        dst[j]     = (uint8_t)B64_TABLE[v >> 2];
        dst[j + 1] = (uint8_t)B64_TABLE[(v & 0x03) << 4];
        dst[j + 2] = '=';
        dst[j + 3] = '=';
    } else if (rem == 2) {
        uint32_t v = ((uint32_t)src[i] << 8) | (uint32_t)src[i + 1];
        dst[j]     = (uint8_t)B64_TABLE[(v >> 10) & 0x3F];
        dst[j + 1] = (uint8_t)B64_TABLE[(v >> 4)  & 0x3F];
        dst[j + 2] = (uint8_t)B64_TABLE[(v & 0x0F) << 2];
        dst[j + 3] = '=';
    }
}

#if defined(__AVX512VBMI__) && defined(__AVX512BW__)
static inline __m512i b64_encode_block_avx512(
    const uint8_t *src,
    const __m512i shuf,
    const __m512i mask0,
    const __m512i mul0,
    const __m512i mask1,
    const __m512i mul1,
    const __m512i lut
) {
    __m512i in = _mm512_loadu_si512((const void *)src);
    in = _mm512_permutexvar_epi8(shuf, in);
    __m512i t0 = _mm512_and_si512(in, mask0);
    __m512i t1 = _mm512_mulhi_epu16(t0, mul0);
    __m512i t2 = _mm512_and_si512(in, mask1);
    __m512i t3 = _mm512_mullo_epi16(t2, mul1);
    __m512i idx = _mm512_or_si512(t1, t3);
    return _mm512_permutexvar_epi8(idx, lut);
}

static void encode_avx512(const uint8_t *src, size_t len, uint8_t *dst) {
    static const uint8_t shuf_bytes[64] = {
         1,  0,  2,  1,   4,  3,  5,  4,   7,  6,  8,  7,  10,  9, 11, 10,
        13, 12, 14, 13,  16, 15, 17, 16,  19, 18, 20, 19,  22, 21, 23, 22,
        25, 24, 26, 25,  28, 27, 29, 28,  31, 30, 32, 31,  34, 33, 35, 34,
        37, 36, 38, 37,  40, 39, 41, 40,  43, 42, 44, 43,  46, 45, 47, 46
    };
    const __m512i shuf  = _mm512_loadu_si512((const void *)shuf_bytes);
    const __m512i mask0 = _mm512_set1_epi32(0x0fc0fc00);
    const __m512i mul0  = _mm512_set1_epi32(0x04000040);
    const __m512i mask1 = _mm512_set1_epi32(0x003f03f0);
    const __m512i mul1  = _mm512_set1_epi32(0x01000010);
    const __m512i lut   = _mm512_loadu_si512((const void *)B64_TABLE);

    size_t i = 0, j = 0;
    if (len >= (1u << 20) && (((uintptr_t)dst) & 3u) == 0) {
        size_t mis = ((64u - ((uintptr_t)dst & 63u)) & 63u);
        size_t pre_in = (mis / 4u) * 3u;
        if (pre_in > 0 && pre_in <= len) {
            encode_scalar(src, pre_in, dst);
            i += pre_in;
            j += mis;
        }
        while (i + 208 <= len) {
            __m512i o0 = b64_encode_block_avx512(src + i,       shuf, mask0, mul0, mask1, mul1, lut);
            __m512i o1 = b64_encode_block_avx512(src + i + 48,  shuf, mask0, mul0, mask1, mul1, lut);
            __m512i o2 = b64_encode_block_avx512(src + i + 96,  shuf, mask0, mul0, mask1, mul1, lut);
            __m512i o3 = b64_encode_block_avx512(src + i + 144, shuf, mask0, mul0, mask1, mul1, lut);
            _mm512_stream_si512((__m512i *)(dst + j),       o0);
            _mm512_stream_si512((__m512i *)(dst + j + 64),  o1);
            _mm512_stream_si512((__m512i *)(dst + j + 128), o2);
            _mm512_stream_si512((__m512i *)(dst + j + 192), o3);
            i += 192;
            j += 256;
        }
        _mm_sfence();
    } else {
        /* 4x unrolled: 192 bytes in -> 256 bytes out; need 16 extra readable bytes for last 64B load */
        while (i + 208 <= len) {
            __m512i o0 = b64_encode_block_avx512(src + i,       shuf, mask0, mul0, mask1, mul1, lut);
            __m512i o1 = b64_encode_block_avx512(src + i + 48,  shuf, mask0, mul0, mask1, mul1, lut);
            __m512i o2 = b64_encode_block_avx512(src + i + 96,  shuf, mask0, mul0, mask1, mul1, lut);
            __m512i o3 = b64_encode_block_avx512(src + i + 144, shuf, mask0, mul0, mask1, mul1, lut);
            _mm512_storeu_si512((void *)(dst + j),       o0);
            _mm512_storeu_si512((void *)(dst + j + 64),  o1);
            _mm512_storeu_si512((void *)(dst + j + 128), o2);
            _mm512_storeu_si512((void *)(dst + j + 192), o3);
            i += 192;
            j += 256;
        }
    }
    while (i + 64 <= len) {
        __m512i o = b64_encode_block_avx512(src + i, shuf, mask0, mul0, mask1, mul1, lut);
        _mm512_storeu_si512((void *)(dst + j), o);
        i += 48;
        j += 64;
    }
    if (i < len) {
        encode_scalar(src + i, len - i, dst + j);
    }
}
#endif

static PyObject *py_b64encode(PyObject *self, PyObject *arg) {
    Py_buffer view;
    if (PyObject_GetBuffer(arg, &view, PyBUF_SIMPLE) < 0) {
        return NULL;
    }
    size_t len = (size_t)view.len;
    if (len == 0) {
        PyBuffer_Release(&view);
        return PyBytes_FromStringAndSize("", 0);
    }
    size_t out_len = ((len + 2) / 3) * 4;
    PyObject *out = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)out_len);
    if (!out) {
        PyBuffer_Release(&view);
        return NULL;
    }
    uint8_t *dst = (uint8_t *)PyBytes_AS_STRING(out);
    if (out_len >= (4u << 20)) {
        uintptr_t p = (uintptr_t)dst;
        uintptr_t aligned = (p + 4095u) & ~(uintptr_t)4095u;
        if (aligned < p + out_len) {
            madvise((void *)aligned, (p + out_len) - aligned, MADV_HUGEPAGE);
        }
    }
    const uint8_t *src = (const uint8_t *)view.buf;
#if defined(__AVX512VBMI__) && defined(__AVX512BW__)
    encode_avx512(src, len, dst);
#else
    encode_scalar(src, len, dst);
#endif
    PyBuffer_Release(&view);
    return out;
}

static PyMethodDef methods[] = {
    {"b64encode", py_b64encode, METH_O, "AVX-512 VBMI Base64 encode"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_b64_fast",
    NULL,
    -1,
    methods
};

PyMODINIT_FUNC PyInit__b64_fast(void) {
    return PyModule_Create(&moduledef);
}
