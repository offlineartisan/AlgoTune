#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static uint64_t *g_k1 = NULL, *g_k2 = NULL, *g_tmp = NULL;
static Py_ssize_t g_cap = 0;

static int ensure_bufs(Py_ssize_t need) {
    if (need <= g_cap) return 0;
    Py_ssize_t ncap = need + (need >> 2) + 4096;
    uint64_t *p1 = (uint64_t *)realloc(g_k1, (size_t)ncap * sizeof(uint64_t));
    uint64_t *p2 = (uint64_t *)realloc(g_k2, (size_t)ncap * sizeof(uint64_t));
    uint64_t *pt = (uint64_t *)realloc(g_tmp, (size_t)ncap * sizeof(uint64_t));
    if (!p1 || !p2 || !pt) {
        if (p1) g_k1 = p1;
        if (p2) g_k2 = p2;
        if (pt) g_tmp = pt;
        PyErr_NoMemory();
        return -1;
    }
    g_k1 = p1; g_k2 = p2; g_tmp = pt;
    g_cap = ncap;
    return 0;
}

static inline uint64_t double_to_key(double x) {
    uint64_t u;
    memcpy(&u, &x, 8);
    if (u == (1ULL << 63)) u = 0;
    uint64_t mask = (uint64_t)((int64_t)u >> 63) | (1ULL << 63);
    return u ^ mask;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a;
    uint64_t y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

/* L1-cache-resident 3-pass 11-bit LSD radix sort on upper 33 bits (bits 31..63)
 * + exact linear cleanup for lower 31 bits.
 * 2048 buckets * 4B = 8 KB per histogram -> fits completely in L1d! */
static int unpack_and_fast_sort(PyObject *obj, uint64_t *a, uint64_t *tmp, Py_ssize_t n) {
    uint32_t h0[2048], h1[2048], h2[2048];
    memset(h0, 0, sizeof(h0));
    memset(h1, 0, sizeof(h1));
    memset(h2, 0, sizeof(h2));

    if (PyList_CheckExact(obj)) {
        PyObject **items = ((PyListObject *)obj)->ob_item;
        for (Py_ssize_t i = 0; i < n; i++) {
            if (i + 16 < n) __builtin_prefetch(items[i + 16], 0, 0);
            PyObject *it = items[i];
            double v;
            if (PyFloat_CheckExact(it)) {
                v = PyFloat_AS_DOUBLE(it);
            } else {
                v = PyFloat_AsDouble(it);
                if (v == -1.0 && PyErr_Occurred()) return -1;
            }
            if (isnan(v)) return 1;
            uint64_t k = double_to_key(v);
            a[i] = k;
            h0[(k >> 31) & 0x7FF]++;
            h1[(k >> 42) & 0x7FF]++;
            h2[k >> 53]++;
        }
    } else {
        PyArrayObject *arr = (PyArrayObject *)PyArray_FROM_OTF(obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
        if (!arr) return -1;
        const double *src = (const double *)PyArray_DATA(arr);
        for (Py_ssize_t i = 0; i < n; i++) {
            double v = src[i];
            if (isnan(v)) { Py_DECREF(arr); return 1; }
            uint64_t k = double_to_key(v);
            a[i] = k;
            h0[(k >> 31) & 0x7FF]++;
            h1[(k >> 42) & 0x7FF]++;
            h2[k >> 53]++;
        }
        Py_DECREF(arr);
    }

    uint32_t *hists[3] = {h0, h1, h2};
    const int shifts[3] = {31, 42, 53};
    uint64_t *cur = a;
    uint64_t *nxt = tmp;

    for (int pass = 0; pass < 3; pass++) {
        uint32_t *h = hists[pass];
        int shift = shifts[pass];
        uint32_t sum = 0;
        int single = 0;
        for (int j = 0; j < 2048; j++) {
            uint32_t c = h[j];
            if (c == (uint32_t)n) { single = 1; break; }
            h[j] = sum;
            sum += c;
        }
        if (single) continue;
        for (Py_ssize_t i = 0; i < n; i++) {
            uint64_t k = cur[i];
            nxt[h[(k >> shift) & 0x7FF]++] = k;
        }
        uint64_t *sw = cur; cur = nxt; nxt = sw;
    }

    if (cur != a) {
        memcpy(a, cur, (size_t)n * sizeof(uint64_t));
    }

    /* Exact cleanup within runs of identical upper 33 bits */
    Py_ssize_t i = 0;
    while (i < n) {
        uint64_t hi = a[i] >> 31;
        Py_ssize_t j = i + 1;
        while (j < n && (a[j] >> 31) == hi) j++;
        Py_ssize_t len = j - i;
        if (len == 2) {
            if (a[i] > a[i + 1]) {
                uint64_t t = a[i]; a[i] = a[i + 1]; a[i + 1] = t;
            }
        } else if (len > 2 && len <= 32) {
            for (Py_ssize_t p = i + 1; p < j; p++) {
                uint64_t key = a[p];
                Py_ssize_t q = p - 1;
                while (q >= i && a[q] > key) {
                    a[q + 1] = a[q];
                    q--;
                }
                a[q + 1] = key;
            }
        } else if (len > 32) {
            qsort(a + i, (size_t)len, sizeof(uint64_t), cmp_u64);
        }
        i = j;
    }
    return 0;
}

static PyObject *ks_2samp_stat(PyObject *self, PyObject *args) {
    PyObject *s1_obj, *s2_obj;
    if (!PyArg_ParseTuple(args, "OO", &s1_obj, &s2_obj)) {
        return NULL;
    }

    Py_ssize_t n1 = PyObject_Length(s1_obj);
    Py_ssize_t n2 = PyObject_Length(s2_obj);
    if (n1 < 0 || n2 < 0) return NULL;
    if (n1 == 0 || n2 == 0) Py_RETURN_NONE;

    Py_ssize_t nmax = n1 > n2 ? n1 : n2;
    if (ensure_bufs(nmax) < 0) return NULL;

    int r1 = unpack_and_fast_sort(s1_obj, g_k1, g_tmp, n1);
    if (r1 < 0) return NULL;
    if (r1 == 1) Py_RETURN_NONE;

    int r2 = unpack_and_fast_sort(s2_obj, g_k2, g_tmp, n2);
    if (r2 < 0) return NULL;
    if (r2 == 1) Py_RETURN_NONE;

    const uint64_t *k1 = g_k1;
    const uint64_t *k2 = g_k2;
    double d = 0.0;
    Py_ssize_t i = 0, j = 0;

    if (n1 == n2) {
        Py_ssize_t max_diff = 0;
        while (i < n1 && j < n2) {
            uint64_t v1 = k1[i];
            uint64_t v2 = k2[j];
            if (v1 < v2) {
                do { i++; } while (i < n1 && k1[i] == v1);
            } else if (v2 < v1) {
                do { j++; } while (j < n2 && k2[j] == v2);
            } else {
                do { i++; } while (i < n1 && k1[i] == v1);
                do { j++; } while (j < n2 && k2[j] == v2);
            }
            Py_ssize_t diff = i - j;
            if (diff < 0) diff = -diff;
            if (diff > max_diff) max_diff = diff;
        }
        d = (double)max_diff / (double)n1;
    } else {
        __int128 max_diff = 0;
        while (i < n1 && j < n2) {
            uint64_t v1 = k1[i];
            uint64_t v2 = k2[j];
            if (v1 < v2) {
                do { i++; } while (i < n1 && k1[i] == v1);
            } else if (v2 < v1) {
                do { j++; } while (j < n2 && k2[j] == v2);
            } else {
                do { i++; } while (i < n1 && k1[i] == v1);
                do { j++; } while (j < n2 && k2[j] == v2);
            }
            __int128 diff = (__int128)i * (__int128)n2 - (__int128)j * (__int128)n1;
            if (diff < 0) diff = -diff;
            if (diff > max_diff) max_diff = diff;
        }
        d = (double)max_diff / ((double)n1 * (double)n2);
    }

    return Py_BuildValue("(dnn)", d, n1, n2);
}

static PyMethodDef methods[] = {
    {"ks_2samp_stat", ks_2samp_stat, METH_VARARGS, "Fast 2-sample KS statistic via L1-resident radix sort"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_ks2samp_ext",
    NULL,
    -1,
    methods
};

PyMODINIT_FUNC PyInit__ks2samp_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
