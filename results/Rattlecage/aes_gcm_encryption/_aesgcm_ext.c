#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <openssl/evp.h>
#include <sys/mman.h>
#include <stdint.h>

static EVP_CIPHER_CTX *g_ctx = NULL;

static PyObject *encrypt_aes_gcm(PyObject *self, PyObject *args) {
    Py_buffer key, nonce, pt, aad;
    PyObject *aad_obj;
    if (!PyArg_ParseTuple(args, "y*y*y*O", &key, &nonce, &pt, &aad_obj)) {
        return NULL;
    }

    int has_aad = 0;
    if (aad_obj != Py_None) {
        if (PyObject_GetBuffer(aad_obj, &aad, PyBUF_SIMPLE) < 0) {
            PyBuffer_Release(&key);
            PyBuffer_Release(&nonce);
            PyBuffer_Release(&pt);
            return NULL;
        }
        has_aad = 1;
    }

    const EVP_CIPHER *cipher = NULL;
    if (key.len == 16) {
        cipher = EVP_aes_128_gcm();
    } else if (key.len == 24) {
        cipher = EVP_aes_192_gcm();
    } else if (key.len == 32) {
        cipher = EVP_aes_256_gcm();
    } else {
        if (has_aad) PyBuffer_Release(&aad);
        PyBuffer_Release(&key);
        PyBuffer_Release(&nonce);
        PyBuffer_Release(&pt);
        PyErr_SetString(PyExc_ValueError, "Invalid AES key size");
        return NULL;
    }

    PyObject *ct_obj = PyBytes_FromStringAndSize(NULL, pt.len);
    if (!ct_obj) {
        if (has_aad) PyBuffer_Release(&aad);
        PyBuffer_Release(&key);
        PyBuffer_Release(&nonce);
        PyBuffer_Release(&pt);
        return NULL;
    }
    PyObject *tag_obj = PyBytes_FromStringAndSize(NULL, 16);
    if (!tag_obj) {
        Py_DECREF(ct_obj);
        if (has_aad) PyBuffer_Release(&aad);
        PyBuffer_Release(&key);
        PyBuffer_Release(&nonce);
        PyBuffer_Release(&pt);
        return NULL;
    }

    unsigned char *ct_buf = (unsigned char *)PyBytes_AS_STRING(ct_obj);
    unsigned char *tag_buf = (unsigned char *)PyBytes_AS_STRING(tag_obj);

#ifdef MADV_HUGEPAGE
    if (pt.len >= 4 * 1024 * 1024) {
        uintptr_t start = ((uintptr_t)ct_buf + (2 * 1024 * 1024 - 1)) & ~((uintptr_t)(2 * 1024 * 1024 - 1));
        uintptr_t end = ((uintptr_t)(ct_buf + pt.len)) & ~((uintptr_t)(2 * 1024 * 1024 - 1));
        if (end > start) {
            madvise((void *)start, end - start, MADV_HUGEPAGE);
        }
    }
#endif

    EVP_CIPHER_CTX *ctx = g_ctx;
    if (!ctx) {
        ctx = EVP_CIPHER_CTX_new();
        g_ctx = ctx;
    } else {
        EVP_CIPHER_CTX_reset(ctx);
    }

    int ok = 1;
    int outlen = 0;

    if (ok && EVP_EncryptInit_ex(ctx, cipher, NULL, NULL, NULL) != 1) ok = 0;
    if (ok && nonce.len != 12) {
        if (EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_IVLEN, (int)nonce.len, NULL) != 1) ok = 0;
    }
    if (ok && EVP_EncryptInit_ex(ctx, NULL, NULL, (const unsigned char *)key.buf, (const unsigned char *)nonce.buf) != 1) ok = 0;

    if (ok && has_aad && aad.len > 0) {
        const unsigned char *aad_ptr = (const unsigned char *)aad.buf;
        Py_ssize_t rem = aad.len;
        while (rem > 0) {
            int chunk = rem > (1 << 30) ? (1 << 30) : (int)rem;
            if (EVP_EncryptUpdate(ctx, NULL, &outlen, aad_ptr, chunk) != 1) {
                ok = 0;
                break;
            }
            aad_ptr += chunk;
            rem -= chunk;
        }
    }

    if (ok && pt.len > 0) {
        const unsigned char *pt_ptr = (const unsigned char *)pt.buf;
        unsigned char *dst_ptr = ct_buf;
        Py_ssize_t rem = pt.len;
        while (rem > 0) {
            int chunk = rem > (1 << 30) ? (1 << 30) : (int)rem;
            if (EVP_EncryptUpdate(ctx, dst_ptr, &outlen, pt_ptr, chunk) != 1) {
                ok = 0;
                break;
            }
            pt_ptr += chunk;
            dst_ptr += outlen;
            rem -= chunk;
        }
    }

    if (ok && EVP_EncryptFinal_ex(ctx, ct_buf + pt.len, &outlen) != 1) ok = 0;
    if (ok && EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_GET_TAG, 16, tag_buf) != 1) ok = 0;

    if (has_aad) PyBuffer_Release(&aad);
    PyBuffer_Release(&key);
    PyBuffer_Release(&nonce);
    PyBuffer_Release(&pt);

    if (!ok) {
        Py_DECREF(ct_obj);
        Py_DECREF(tag_obj);
        PyErr_SetString(PyExc_RuntimeError, "OpenSSL AES-GCM encryption failed");
        return NULL;
    }

    PyObject *res = PyDict_New();
    if (!res) {
        Py_DECREF(ct_obj);
        Py_DECREF(tag_obj);
        return NULL;
    }
    PyDict_SetItemString(res, "ciphertext", ct_obj);
    PyDict_SetItemString(res, "tag", tag_obj);
    Py_DECREF(ct_obj);
    Py_DECREF(tag_obj);
    return res;
}

static PyMethodDef methods[] = {
    {"encrypt_aes_gcm", encrypt_aes_gcm, METH_VARARGS, "Fast OpenSSL AES-GCM encryption"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_aesgcm_ext",
    NULL,
    -1,
    methods
};

PyMODINIT_FUNC PyInit__aesgcm_ext(void) {
    return PyModule_Create(&moduledef);
}
