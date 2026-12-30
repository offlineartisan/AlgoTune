#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>

static PyObject *fast_spmv_workd(PyObject *self, PyObject *args) {
    PyArrayObject *data_arr, *idx_arr, *ptr_arr, *workd_arr;
    int N, x_off, y_off;
    if (!PyArg_ParseTuple(args, "O!O!O!O!iii",
                          &PyArray_Type, &data_arr,
                          &PyArray_Type, &idx_arr,
                          &PyArray_Type, &ptr_arr,
                          &PyArray_Type, &workd_arr,
                          &N, &x_off, &y_off)) {
        return NULL;
    }

    const double * __restrict__ data = (const double *)PyArray_DATA(data_arr);
    const int * __restrict__ indices = (const int *)PyArray_DATA(idx_arr);
    const int * __restrict__ indptr  = (const int *)PyArray_DATA(ptr_arr);
    double *workd = (double *)PyArray_DATA(workd_arr);
    const double * __restrict__ x = workd + x_off;
    double * __restrict__ y = workd + y_off;

    for (int i = 0; i < N; ++i) {
        int p = indptr[i];
        int end = indptr[i + 1];
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (; p + 4 <= end; p += 4) {
            s0 += data[p]     * x[indices[p]];
            s1 += data[p + 1] * x[indices[p + 1]];
            s2 += data[p + 2] * x[indices[p + 2]];
            s3 += data[p + 3] * x[indices[p + 3]];
        }
        double s = (s0 + s1) + (s2 + s3);
        for (; p < end; ++p) {
            s += data[p] * x[indices[p]];
        }
        y[i] = s;
    }

    Py_RETURN_NONE;
}

static PyMethodDef Methods[] = {
    {"spmv_workd", fast_spmv_workd, METH_VARARGS, "Fast zero-copy CSR SpMV on ARPACK workd"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_fast_eigs", NULL, -1, Methods
};

PyMODINIT_FUNC PyInit__fast_eigs(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
