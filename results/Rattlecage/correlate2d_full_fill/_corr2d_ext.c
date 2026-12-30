#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <fftw3.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct {
    int ph;
    int pw;
    int cw;
    double* bufA;
    double* bufB;
    fftw_complex* freqA;
    fftw_complex* freqB;
    fftw_plan plan_r2c_A;
    fftw_plan plan_r2c_B;
    fftw_plan plan_c2r;
} PlanEntry;

#define MAX_CACHE 16
static PlanEntry g_cache[MAX_CACHE];
static int g_cache_cnt = 0;

static int next_smooth_size(int n, int even_req) {
    if (n <= 1) return even_req ? 2 : 1;
    int cur = n;
    if (even_req && (cur & 1)) cur++;
    while (1) {
        int x = cur;
        while ((x & 1) == 0) x >>= 1;
        while (x % 3 == 0) x /= 3;
        while (x % 5 == 0) x /= 5;
        while (x % 7 == 0) x /= 7;
        if (x == 1) return cur;
        cur += even_req ? 2 : 1;
    }
}

static PlanEntry* get_plan(int ph, int pw) {
    for (int i = 0; i < g_cache_cnt; ++i) {
        if (g_cache[i].ph == ph && g_cache[i].pw == pw) {
            return &g_cache[i];
        }
    }
    int slot = g_cache_cnt;
    if (slot >= MAX_CACHE) {
        slot = MAX_CACHE - 1;
        fftw_destroy_plan(g_cache[slot].plan_r2c_A);
        fftw_destroy_plan(g_cache[slot].plan_r2c_B);
        fftw_destroy_plan(g_cache[slot].plan_c2r);
        fftw_free(g_cache[slot].bufA);
        fftw_free(g_cache[slot].bufB);
        fftw_free(g_cache[slot].freqA);
        fftw_free(g_cache[slot].freqB);
    } else {
        g_cache_cnt++;
    }
    PlanEntry* e = &g_cache[slot];
    e->ph = ph;
    e->pw = pw;
    e->cw = pw / 2 + 1;
    e->bufA = (double*)fftw_malloc(sizeof(double) * (size_t)ph * pw);
    e->bufB = (double*)fftw_malloc(sizeof(double) * (size_t)ph * pw);
    e->freqA = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * (size_t)ph * e->cw);
    e->freqB = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * (size_t)ph * e->cw);
    e->plan_r2c_A = fftw_plan_dft_r2c_2d(ph, pw, e->bufA, e->freqA, FFTW_MEASURE);
    e->plan_r2c_B = fftw_plan_dft_r2c_2d(ph, pw, e->bufB, e->freqB, FFTW_MEASURE);
    e->plan_c2r   = fftw_plan_dft_c2r_2d(ph, pw, e->freqA, e->bufA, FFTW_MEASURE);
    return e;
}

static PyObject* correlate2d_full(PyObject* self, PyObject* args) {
    PyObject *a_obj, *b_obj;
    if (!PyArg_ParseTuple(args, "OO", &a_obj, &b_obj)) return NULL;

    PyArrayObject* a_arr = (PyArrayObject*)PyArray_FROM_OTF(a_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    if (!a_arr) return NULL;
    PyArrayObject* b_arr = (PyArrayObject*)PyArray_FROM_OTF(b_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    if (!b_arr) { Py_DECREF(a_arr); return NULL; }

    int h1 = (int)PyArray_DIM(a_arr, 0);
    int w1 = (int)PyArray_DIM(a_arr, 1);
    int h2 = (int)PyArray_DIM(b_arr, 0);
    int w2 = (int)PyArray_DIM(b_arr, 1);
    int out_h = h1 + h2 - 1;
    int out_w = w1 + w2 - 1;

    npy_intp out_dims[2] = {out_h, out_w};
    PyArrayObject* out_arr = (PyArrayObject*)PyArray_SimpleNew(2, out_dims, NPY_DOUBLE);
    if (!out_arr) { Py_DECREF(a_arr); Py_DECREF(b_arr); return NULL; }

    const double* A = (const double*)PyArray_DATA(a_arr);
    const double* B = (const double*)PyArray_DATA(b_arr);
    double* OUT = (double*)PyArray_DATA(out_arr);

    // Direct path for tiny kernels
    if ((long long)h1 * w1 * h2 * w2 <= 32768LL) {
        memset(OUT, 0, sizeof(double) * (size_t)out_h * out_w);
        for (int r1 = 0; r1 < h1; ++r1) {
            const double* arow = A + (size_t)r1 * w1;
            for (int r2 = 0; r2 < h2; ++r2) {
                const double* brow = B + (size_t)(h2 - 1 - r2) * w2;
                double* orow = OUT + (size_t)(r1 + r2) * out_w;
                for (int c1 = 0; c1 < w1; ++c1) {
                    double av = arow[c1];
                    for (int c2 = 0; c2 < w2; ++c2) {
                        orow[c1 + c2] += av * brow[w2 - 1 - c2];
                    }
                }
            }
        }
        Py_DECREF(a_arr);
        Py_DECREF(b_arr);
        return (PyObject*)out_arr;
    }

    int ph = next_smooth_size(out_h, 0);
    int pw = next_smooth_size(out_w, 1);
    PlanEntry* e = get_plan(ph, pw);

    double* bufA = e->bufA;
    double* bufB = e->bufB;

    // Copy A into bufA with zero padding
    size_t tailA = (size_t)(pw - w1) * sizeof(double);
    for (int r = 0; r < h1; ++r) {
        double* dst = bufA + (size_t)r * pw;
        memcpy(dst, A + (size_t)r * w1, (size_t)w1 * sizeof(double));
        if (tailA) memset(dst + w1, 0, tailA);
    }
    if (ph > h1) {
        memset(bufA + (size_t)h1 * pw, 0, (size_t)(ph - h1) * pw * sizeof(double));
    }

    // Copy flipped B into bufB with zero padding
    size_t tailB = (size_t)(pw - w2) * sizeof(double);
    for (int r = 0; r < h2; ++r) {
        double* dst = bufB + (size_t)r * pw;
        const double* src = B + (size_t)(h2 - 1 - r) * w2;
        for (int c = 0; c < w2; ++c) {
            dst[c] = src[w2 - 1 - c];
        }
        if (tailB) memset(dst + w2, 0, tailB);
    }
    if (ph > h2) {
        memset(bufB + (size_t)h2 * pw, 0, (size_t)(ph - h2) * pw * sizeof(double));
    }

    fftw_execute(e->plan_r2c_A);
    fftw_execute(e->plan_r2c_B);

    const double inv_n = 1.0 / ((double)ph * (double)pw);
    const size_t nfreq = (size_t)ph * e->cw;
    double* __restrict fA = (double*)e->freqA;
    const double* __restrict fB = (const double*)e->freqB;
    for (size_t i = 0; i < nfreq; ++i) {
        double ar = fA[2 * i], ai = fA[2 * i + 1];
        double br = fB[2 * i], bi = fB[2 * i + 1];
        fA[2 * i]     = (ar * br - ai * bi) * inv_n;
        fA[2 * i + 1] = (ar * bi + ai * br) * inv_n;
    }

    fftw_execute(e->plan_c2r);

    for (int r = 0; r < out_h; ++r) {
        memcpy(OUT + (size_t)r * out_w, bufA + (size_t)r * pw, (size_t)out_w * sizeof(double));
    }

    Py_DECREF(a_arr);
    Py_DECREF(b_arr);
    return (PyObject*)out_arr;
}

static PyMethodDef methods[] = {
    {"correlate2d_full", correlate2d_full, METH_VARARGS, "Fast 2D full correlation via FFTW3"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_corr2d_ext", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__corr2d_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
