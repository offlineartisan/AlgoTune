#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <immintrin.h>
#include <stdlib.h>

/*
 * Single-pass fused cumulative Simpson along the last axis for uniform spacing dx.
 * Processes 4 rows simultaneously to hide FMA latency and saturate cache/memory bandwidth.
 */
static PyObject *cum_simpson_f64(PyObject *self, PyObject *args) {
    PyObject *y_obj, *out_obj;
    double dx;
    if (!PyArg_ParseTuple(args, "OdO", &y_obj, &dx, &out_obj)) return NULL;

    PyArrayObject *y_arr = (PyArrayObject *)PyArray_FROM_OTF(y_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    if (!y_arr) return NULL;
    PyArrayObject *out_arr = (PyArrayObject *)out_obj;

    int ndim = PyArray_NDIM(y_arr);
    npy_intp N = PyArray_DIM(y_arr, ndim - 1);
    npy_intp M = PyArray_SIZE(y_arr) / N;
    npy_intp out_N = N - 1;

    const double * __restrict__ y_base = (const double *)PyArray_DATA(y_arr);
    double * __restrict__ o_base = (double *)PyArray_DATA(out_arr);

    const double c = dx / 12.0;
    const double c3 = dx / 3.0;

    if (N >= 3) {
        npy_intp r = 0;
        /* Process 4 rows simultaneously to eliminate loop-carried FMA latency stall */
        for (; r + 3 < M; r += 4) {
            const double * __restrict__ y0 = y_base + (r + 0) * N;
            const double * __restrict__ y1 = y_base + (r + 1) * N;
            const double * __restrict__ y2 = y_base + (r + 2) * N;
            const double * __restrict__ y3 = y_base + (r + 3) * N;
            double * __restrict__ o0 = o_base + (r + 0) * out_N;
            double * __restrict__ o1 = o_base + (r + 1) * out_N;
            double * __restrict__ o2 = o_base + (r + 2) * out_N;
            double * __restrict__ o3 = o_base + (r + 3) * out_N;

            double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
            npy_intp k = 0;
            for (; k + 2 < N; k += 2) {
                double a0 = y0[k], b0 = y0[k + 1], d0 = y0[k + 2];
                double a1 = y1[k], b1 = y1[k + 1], d1 = y1[k + 2];
                double a2 = y2[k], b2 = y2[k + 1], d2 = y2[k + 2];
                double a3 = y3[k], b3 = y3[k + 1], d3 = y3[k + 2];

                o0[k] = acc0 + c * (5.0 * a0 + 8.0 * b0 - d0);
                o1[k] = acc1 + c * (5.0 * a1 + 8.0 * b1 - d1);
                o2[k] = acc2 + c * (5.0 * a2 + 8.0 * b2 - d2);
                o3[k] = acc3 + c * (5.0 * a3 + 8.0 * b3 - d3);

                acc0 += c3 * (a0 + 4.0 * b0 + d0);
                acc1 += c3 * (a1 + 4.0 * b1 + d1);
                acc2 += c3 * (a2 + 4.0 * b2 + d2);
                acc3 += c3 * (a3 + 4.0 * b3 + d3);

                o0[k + 1] = acc0;
                o1[k + 1] = acc1;
                o2[k + 1] = acc2;
                o3[k + 1] = acc3;
            }
            if (k < out_N) {
                o0[k] = acc0 + c * (-y0[N - 3] + 8.0 * y0[N - 2] + 5.0 * y0[N - 1]);
                o1[k] = acc1 + c * (-y1[N - 3] + 8.0 * y1[N - 2] + 5.0 * y1[N - 1]);
                o2[k] = acc2 + c * (-y2[N - 3] + 8.0 * y2[N - 2] + 5.0 * y2[N - 1]);
                o3[k] = acc3 + c * (-y3[N - 3] + 8.0 * y3[N - 2] + 5.0 * y3[N - 1]);
            }
        }
        /* Remaining rows */
        for (; r < M; r++) {
            const double * __restrict__ yr = y_base + r * N;
            double * __restrict__ orow = o_base + r * out_N;
            double acc = 0.0;
            npy_intp k = 0;
            for (; k + 2 < N; k += 2) {
                double a = yr[k], b = yr[k + 1], d = yr[k + 2];
                orow[k] = acc + c * (5.0 * a + 8.0 * b - d);
                acc += c3 * (a + 4.0 * b + d);
                orow[k + 1] = acc;
            }
            if (k < out_N) {
                orow[k] = acc + c * (-yr[N - 3] + 8.0 * yr[N - 2] + 5.0 * yr[N - 1]);
            }
        }
    } else if (N == 2) {
        double half_dx = 0.5 * dx;
        for (npy_intp r = 0; r < M; r++) {
            o_base[r] = half_dx * (y_base[2 * r] + y_base[2 * r + 1]);
        }
    }

    Py_DECREF(y_arr);
    Py_INCREF(out_arr);
    return (PyObject *)out_arr;
}

static PyMethodDef methods[] = {
    {"cum_simpson", cum_simpson_f64, METH_VARARGS, "Fast fused cumulative Simpson along last axis"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_csimp_ext", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__csimp_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
