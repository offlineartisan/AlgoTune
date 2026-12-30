#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <immintrin.h>
#include <stddef.h>

static void simpson_1d_kernel(const double * __restrict__ y, double * __restrict__ out, Py_ssize_t n, double dx) {
    if (n <= 1) return;
    if (n == 2) {
        out[0] = 0.5 * dx * (y[0] + y[1]);
        return;
    }

    const double c12 = dx * (1.0 / 12.0);
    const double c3  = dx * (1.0 / 3.0);
    Py_ssize_t pairs = (n - 1) / 2;
    Py_ssize_t k = 0;
    double acc = 0.0;

#ifdef __AVX512F__
    const __m512d vc12 = _mm512_set1_pd(c12);
    const __m512d vc3  = _mm512_set1_pd(c3);
    const __m512d v4   = _mm512_set1_pd(4.0);
    const __m512d v5   = _mm512_set1_pd(5.0);
    const __m512d v8   = _mm512_set1_pd(8.0);

    const __m512i idx_even  = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
    const __m512i idx_odd   = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
    const __m512i idx_sh1   = _mm512_setr_epi64(0, 0, 1, 2, 3, 4, 5, 6);
    const __m512i idx_sh2   = _mm512_setr_epi64(0, 0, 0, 1, 2, 3, 4, 5);
    const __m512i idx_sh4   = _mm512_setr_epi64(0, 0, 0, 0, 0, 1, 2, 3);
    const __m512i idx_lo_il = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
    const __m512i idx_hi_il = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
    const __m512i idx_prev  = _mm512_setr_epi64(8, 0, 1, 2, 3, 4, 5, 6);
    const __m512i idx_last  = _mm512_set1_epi64(7);

    __m512d vacc = _mm512_setzero_pd();

    for (; k + 8 <= pairs; k += 8) {
        const double *yp = y + 2 * k;
        __m512d a0 = _mm512_loadu_pd(yp);       // y[0..7]
        __m512d a1 = _mm512_loadu_pd(yp + 8);   // y[8..15]
        __m512d a2 = _mm512_loadu_pd(yp + 16);  // y[16..23] (only lane 0 needed, y[2k+16] is valid since 2k+16 <= n-1)

        __m512d e0 = _mm512_permutex2var_pd(a0, idx_even, a1); // y[0,2,4,6,8,10,12,14]
        __m512d od = _mm512_permutex2var_pd(a0, idx_odd,  a1); // y[1,3,5,7,9,11,13,15]
        // e1 = y[2,4,6,8,10,12,14,16]
        __m512d e1 = _mm512_permutex2var_pd(e0, _mm512_setr_epi64(1, 2, 3, 4, 5, 6, 7, 8), a2);

        // pair_sum = c3 * (e0 + 4*od + e1)
        __m512d psum = _mm512_mul_pd(vc3, _mm512_add_pd(_mm512_fmadd_pd(v4, od, e0), e1));
        // first_half = c12 * (5*e0 + 8*od - e1)
        __m512d fhalf = _mm512_mul_pd(vc12, _mm512_sub_pd(_mm512_fmadd_pd(v8, od, _mm512_mul_pd(v5, e0)), e1));

        // 8-wide inclusive prefix sum of psum
        __m512d s = psum;
        s = _mm512_mask_add_pd(s, 0xFE, s, _mm512_permutexvar_pd(idx_sh1, s));
        s = _mm512_mask_add_pd(s, 0xFC, s, _mm512_permutexvar_pd(idx_sh2, s));
        s = _mm512_mask_add_pd(s, 0xF0, s, _mm512_permutexvar_pd(idx_sh4, s));

        __m512d res_odd = _mm512_add_pd(s, vacc);
        // prev_acc = [vacc[0], res_odd[0..6]]
        __m512d prev_acc = _mm512_permutex2var_pd(res_odd, idx_prev, vacc);
        __m512d res_even = _mm512_add_pd(prev_acc, fhalf);

        // Interleave res_even and res_odd into 16 contiguous outputs
        __m512d out0 = _mm512_permutex2var_pd(res_even, idx_lo_il, res_odd);
        __m512d out1 = _mm512_permutex2var_pd(res_even, idx_hi_il, res_odd);
        _mm512_storeu_pd(out + 2 * k, out0);
        _mm512_storeu_pd(out + 2 * k + 8, out1);

        vacc = _mm512_permutexvar_pd(idx_last, res_odd);
    }
    acc = _mm512_cvtsd_f64(vacc);
#endif

    for (; k < pairs; ++k) {
        double y0 = y[2 * k];
        double y1 = y[2 * k + 1];
        double y2 = y[2 * k + 2];
        out[2 * k]     = acc + c12 * (5.0 * y0 + 8.0 * y1 - y2);
        acc           += c3 * (y0 + 4.0 * y1 + y2);
        out[2 * k + 1] = acc;
    }

    if ((n - 1) & 1) {
        out[n - 2] = acc + c12 * (-y[n - 3] + 8.0 * y[n - 2] + 5.0 * y[n - 1]);
    }
}

static PyObject *fast_cumulative_simpson(PyObject *self, PyObject *args) {
    PyObject *y_obj;
    double dx;
    if (!PyArg_ParseTuple(args, "Od", &y_obj, &dx)) {
        return NULL;
    }
    PyArrayObject *y_arr = (PyArrayObject *)PyArray_FROM_OTF(y_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!y_arr) return NULL;
    Py_ssize_t n = PyArray_SIZE(y_arr);
    npy_intp out_n = (n > 0) ? (n - 1) : 0;
    PyArrayObject *out_arr = (PyArrayObject *)PyArray_SimpleNew(1, &out_n, NPY_DOUBLE);
    if (!out_arr) {
        Py_DECREF(y_arr);
        return NULL;
    }
    simpson_1d_kernel((const double *)PyArray_DATA(y_arr), (double *)PyArray_DATA(out_arr), n, dx);
    Py_DECREF(y_arr);
    return (PyObject *)out_arr;
}

static PyMethodDef Methods[] = {
    {"cumulative_simpson_1d", fast_cumulative_simpson, METH_VARARGS, "Fast AVX-512 cumulative Simpson 1D"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_fast_simpson", NULL, -1, Methods
};

PyMODINIT_FUNC PyInit__fast_simpson(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
