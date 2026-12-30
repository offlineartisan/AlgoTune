#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <fftw3.h>
#include <immintrin.h>
#include <sys/mman.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

typedef struct {
    Py_ssize_t L;
    double *buf_x; /* in-place: size 2*(L/2+1) doubles */
    double *buf_y; /* in-place: size 2*(L/2+1) doubles */
    fftw_plan plan_r2c;
    fftw_plan plan_c2r;
} CachedPlan;

#define PLAN_CACHE_SIZE 24
static CachedPlan g_cache[PLAN_CACHE_SIZE];
static int g_cache_count = 0;

static Py_ssize_t next_fast_len(Py_ssize_t n) {
    if (n <= 8) return 8;
    Py_ssize_t best = 8;
    while (best < n) best <<= 1;
    for (Py_ssize_t p7 = 1; p7 < best; p7 *= 7) {
        for (Py_ssize_t p5 = p7; p5 < best; p5 *= 5) {
            for (Py_ssize_t p3 = p5; p3 < best; p3 *= 3) {
                Py_ssize_t v = p3 * 8; /* multiple of 8 for AVX-512 alignment */
                while (v < n) v <<= 1;
                if (v < best) best = v;
            }
        }
    }
    return best;
}

static CachedPlan *get_plan(Py_ssize_t L) {
    for (int i = 0; i < g_cache_count; i++) {
        if (g_cache[i].L == L) {
            return &g_cache[i];
        }
    }
    int slot = g_cache_count < PLAN_CACHE_SIZE ? g_cache_count++ : (PLAN_CACHE_SIZE - 1);
    if (g_cache[slot].L != 0) {
        fftw_destroy_plan(g_cache[slot].plan_r2c);
        fftw_destroy_plan(g_cache[slot].plan_c2r);
        fftw_free(g_cache[slot].buf_x);
        fftw_free(g_cache[slot].buf_y);
    }
    CachedPlan *p = &g_cache[slot];
    p->L = L;
    size_t pad_doubles = (size_t)(2 * (L / 2 + 1));
    p->buf_x = (double *)fftw_malloc(sizeof(double) * pad_doubles);
    p->buf_y = (double *)fftw_malloc(sizeof(double) * pad_doubles);
    /* Aligned in-place SIMD plans */
    p->plan_r2c = fftw_plan_dft_r2c_1d((int)L, p->buf_x, (fftw_complex *)p->buf_x, FFTW_ESTIMATE);
    p->plan_c2r = fftw_plan_dft_c2r_1d((int)L, (fftw_complex *)p->buf_x, p->buf_x, FFTW_ESTIMATE);
    return p;
}

static int unpack_doubles(PyObject *obj, double *dst, Py_ssize_t n) {
    if (PyList_CheckExact(obj)) {
        PyObject **items = ((PyListObject *)obj)->ob_item;
        Py_ssize_t i = 0;
        for (; i + 16 < n; i++) {
            __builtin_prefetch(items[i + 16], 0, 0);
            PyObject *it = items[i];
            if (PyFloat_CheckExact(it)) {
                dst[i] = PyFloat_AS_DOUBLE(it);
            } else {
                double v = PyFloat_AsDouble(it);
                if (v == -1.0 && PyErr_Occurred()) return -1;
                dst[i] = v;
            }
        }
        for (; i < n; i++) {
            PyObject *it = items[i];
            if (PyFloat_CheckExact(it)) {
                dst[i] = PyFloat_AS_DOUBLE(it);
            } else {
                double v = PyFloat_AsDouble(it);
                if (v == -1.0 && PyErr_Occurred()) return -1;
                dst[i] = v;
            }
        }
        return 0;
    }
    if (PyArray_Check(obj)) {
        PyArrayObject *arr = (PyArrayObject *)PyArray_FROM_OTF(obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
        if (!arr) return -1;
        memcpy(dst, PyArray_DATA(arr), (size_t)n * sizeof(double));
        Py_DECREF(arr);
        return 0;
    }
    PyObject *seq = PySequence_Fast(obj, "Expected sequence");
    if (!seq) return -1;
    PyObject **items = PySequence_Fast_ITEMS(seq);
    for (Py_ssize_t i = 0; i < n; i++) {
        double v = PyFloat_AsDouble(items[i]);
        if (v == -1.0 && PyErr_Occurred()) {
            Py_DECREF(seq);
            return -1;
        }
        dst[i] = v;
    }
    Py_DECREF(seq);
    return 0;
}

static PyObject *fft_convolve(PyObject *self, PyObject *args) {
    PyObject *x_obj, *y_obj;
    const char *mode = "full";
    if (!PyArg_ParseTuple(args, "OO|s", &x_obj, &y_obj, &mode)) {
        return NULL;
    }

    Py_ssize_t nx = PyObject_Length(x_obj);
    Py_ssize_t ny = PyObject_Length(y_obj);
    if (nx < 0 || ny < 0) return NULL;

    if (nx == 0 || ny == 0) {
        npy_intp dims[1] = {0};
        return PyArray_SimpleNew(1, dims, NPY_DOUBLE);
    }

    Py_ssize_t full_len = nx + ny - 1;
    Py_ssize_t out_len, start, min_L;

    if (mode[0] == 'f') {
        out_len = full_len;
        start = 0;
        min_L = full_len;
    } else if (mode[0] == 's') {
        out_len = nx;
        start = (ny - 1) / 2;
        Py_ssize_t c1 = start + out_len;
        Py_ssize_t c2 = full_len - start;
        min_L = c1 > c2 ? c1 : c2;
    } else if (mode[0] == 'v') {
        Py_ssize_t big = nx >= ny ? nx : ny;
        Py_ssize_t small = nx >= ny ? ny : nx;
        out_len = big - small + 1;
        start = small - 1;
        min_L = big;
    } else {
        PyErr_SetString(PyExc_ValueError, "Invalid mode");
        return NULL;
    }

    Py_ssize_t L = next_fast_len(min_L);
    CachedPlan *p = get_plan(L);

    if (unpack_doubles(x_obj, p->buf_x, nx) < 0) return NULL;
    if (L > nx) memset(p->buf_x + nx, 0, (size_t)(L - nx) * sizeof(double));

    if (unpack_doubles(y_obj, p->buf_y, ny) < 0) return NULL;
    if (L > ny) memset(p->buf_y + ny, 0, (size_t)(L - ny) * sizeof(double));

    fftw_execute_dft_r2c(p->plan_r2c, p->buf_x, (fftw_complex *)p->buf_x);
    fftw_execute_dft_r2c(p->plan_r2c, p->buf_y, (fftw_complex *)p->buf_y);

    Py_ssize_t nfreq = L / 2 + 1;
    double inv_L = 1.0 / (double)L;
    double *fx = p->buf_x;
    const double *fy = p->buf_y;

    Py_ssize_t k = 0;
#ifdef __AVX512F__
    __m512d v_invL = _mm512_set1_pd(inv_L);
    for (; k + 4 <= nfreq; k += 4) {
        __m512d a = _mm512_loadu_pd(fx + 2 * k);
        __m512d b = _mm512_loadu_pd(fy + 2 * k);
        b = _mm512_mul_pd(b, v_invL);
        __m512d a_re = _mm512_movedup_pd(a);
        __m512d a_im = _mm512_permute_pd(a, 0xFF);
        __m512d b_sw = _mm512_permute_pd(b, 0x55);
        __m512d res = _mm512_fmaddsub_pd(a_re, b, _mm512_mul_pd(a_im, b_sw));
        _mm512_storeu_pd(fx + 2 * k, res);
    }
#endif
    for (; k < nfreq; k++) {
        double ar = fx[2 * k];
        double ai = fx[2 * k + 1];
        double br = fy[2 * k] * inv_L;
        double bi = fy[2 * k + 1] * inv_L;
        fx[2 * k]     = ar * br - ai * bi;
        fx[2 * k + 1] = ar * bi + ai * br;
    }

    fftw_execute_dft_c2r(p->plan_c2r, (fftw_complex *)p->buf_x, p->buf_x);

    npy_intp dims[1] = {out_len};
    PyObject *out_arr = PyArray_SimpleNew(1, dims, NPY_DOUBLE);
    if (!out_arr) return NULL;
    double *out_ptr = (double *)PyArray_DATA((PyArrayObject *)out_arr);
#ifdef MADV_HUGEPAGE
    size_t obytes = (size_t)out_len * sizeof(double);
    if (obytes >= 4 * 1024 * 1024) {
        uintptr_t st = ((uintptr_t)out_ptr + (2 * 1024 * 1024 - 1)) & ~((uintptr_t)(2 * 1024 * 1024 - 1));
        uintptr_t en = ((uintptr_t)((char *)out_ptr + obytes)) & ~((uintptr_t)(2 * 1024 * 1024 - 1));
        if (en > st) madvise((void *)st, en - st, MADV_HUGEPAGE);
    }
#endif
    memcpy(out_ptr, p->buf_x + start, (size_t)out_len * sizeof(double));
    return out_arr;
}

static PyMethodDef methods[] = {
    {"fft_convolve", fft_convolve, METH_VARARGS, "Fast aligned in-place AVX-512 FFTW3 1D convolution"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_fftconv_ext",
    NULL,
    -1,
    methods
};

PyMODINIT_FUNC PyInit__fftconv_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
