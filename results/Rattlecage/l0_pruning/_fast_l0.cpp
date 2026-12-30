#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

static inline uint64_t dbl_abs_bits(double x) {
    uint64_t b;
    std::memcpy(&b, &x, sizeof(b));
    return b & 0x7FFFFFFFFFFFFFFFULL;
}

static PyObject *fast_l0_prune(PyObject *self, PyObject *args) {
    PyObject *v_obj;
    long long k_ll;
    if (!PyArg_ParseTuple(args, "OL", &v_obj, &k_ll)) {
        return NULL;
    }

    Py_ssize_t n = 0;
    PyArrayObject *out_arr = NULL;
    double *out = NULL;
    uint32_t hist[32768];
    int used_fast_list = 0;

    if (PyList_CheckExact(v_obj)) {
        n = PyList_GET_SIZE(v_obj);
        npy_intp dims[1] = {n};
        if (k_ll <= 0 || n == 0) {
            return PyArray_ZEROS(1, dims, NPY_DOUBLE, 0);
        }
        out_arr = (PyArrayObject *)PyArray_SimpleNew(1, dims, NPY_DOUBLE);
        if (!out_arr) return NULL;
        out = (double *)PyArray_DATA(out_arr);
        PyObject **items = ((PyListObject *)v_obj)->ob_item;

        if (k_ll >= n) {
            int ok = 1;
            for (Py_ssize_t i = 0; i < n; ++i) {
                PyObject *o = items[i];
                if (PyFloat_CheckExact(o)) {
                    out[i] = PyFloat_AS_DOUBLE(o);
                } else {
                    double val = PyFloat_AsDouble(o);
                    if (val == -1.0 && PyErr_Occurred()) { ok = 0; break; }
                    out[i] = val;
                }
            }
            if (!ok) { Py_DECREF(out_arr); return NULL; }
            return (PyObject *)out_arr;
        }

        std::memset(hist, 0, sizeof(hist));
        int ok = 1;
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject *o = items[i];
            double val;
            if (PyFloat_CheckExact(o)) {
                val = PyFloat_AS_DOUBLE(o);
            } else {
                val = PyFloat_AsDouble(o);
                if (val == -1.0 && PyErr_Occurred()) { ok = 0; break; }
            }
            out[i] = val;
            uint64_t ab = dbl_abs_bits(val);
            hist[ab >> 48]++;
        }
        if (!ok) {
            Py_DECREF(out_arr);
            return NULL;
        }
        used_fast_list = 1;
    }

    if (!used_fast_list) {
        PyArrayObject *v_arr = (PyArrayObject *)PyArray_FROM_OTF(v_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
        if (!v_arr) return NULL;
        n = PyArray_SIZE(v_arr);
        npy_intp dims[1] = {n};
        if (k_ll <= 0 || n == 0) {
            Py_DECREF(v_arr);
            return PyArray_ZEROS(1, dims, NPY_DOUBLE, 0);
        }
        out_arr = (PyArrayObject *)PyArray_SimpleNew(1, dims, NPY_DOUBLE);
        if (!out_arr) { Py_DECREF(v_arr); return NULL; }
        out = (double *)PyArray_DATA(out_arr);
        const double *src = (const double *)PyArray_DATA(v_arr);
        if (k_ll >= n) {
            std::memcpy(out, src, (size_t)n * sizeof(double));
            Py_DECREF(v_arr);
            return (PyObject *)out_arr;
        }
        std::memset(hist, 0, sizeof(hist));
        for (Py_ssize_t i = 0; i < n; ++i) {
            double val = src[i];
            out[i] = val;
            uint64_t ab = dbl_abs_bits(val);
            hist[ab >> 48]++;
        }
        Py_DECREF(v_arr);
    }

    Py_ssize_t k = (Py_ssize_t)k_ll;
    Py_ssize_t cum = 0;
    int tb = 32767;
    for (; tb >= 0; --tb) {
        Py_ssize_t c = hist[tb];
        if (cum + c >= k) {
            break;
        }
        cum += c;
    }

    Py_ssize_t need_in_tb = k - cum;
    std::vector<uint64_t> bucket_vals;
    bucket_vals.reserve(hist[tb]);
    uint32_t utb = (uint32_t)tb;
    for (Py_ssize_t i = 0; i < n; ++i) {
        uint64_t ab = dbl_abs_bits(out[i]);
        if ((uint32_t)(ab >> 48) == utb) {
            bucket_vals.push_back(ab);
        }
    }

    // We want the need_in_tb-th largest element in bucket_vals
    size_t idx_pos = bucket_vals.size() - (size_t)need_in_tb;
    std::nth_element(bucket_vals.begin(), bucket_vals.begin() + idx_pos, bucket_vals.end());
    uint64_t thresh = bucket_vals[idx_pos];

    Py_ssize_t gt_in_tb = 0;
    Py_ssize_t eq_in_tb = 0;
    for (uint64_t v : bucket_vals) {
        if (v > thresh) gt_in_tb++;
        else if (v == thresh) eq_in_tb++;
    }
    Py_ssize_t total_gt = cum + gt_in_tb;
    Py_ssize_t keep_eq = k - total_gt;

    if (keep_eq == eq_in_tb) {
        // Keep all elements with ab >= thresh
        for (Py_ssize_t i = 0; i < n; ++i) {
            uint64_t ab = dbl_abs_bits(out[i]);
            if (ab < thresh) {
                out[i] = 0.0;
            }
        }
    } else {
        // Stable mergesort tie-breaking: keep the LAST keep_eq occurrences of ab == thresh
        Py_ssize_t rem = keep_eq;
        for (Py_ssize_t i = n - 1; i >= 0; --i) {
            uint64_t ab = dbl_abs_bits(out[i]);
            if (ab < thresh) {
                out[i] = 0.0;
            } else if (ab == thresh) {
                if (rem > 0) {
                    rem--;
                } else {
                    out[i] = 0.0;
                }
            }
        }
    }

    return (PyObject *)out_arr;
}

static PyMethodDef Methods[] = {
    {"l0_prune", fast_l0_prune, METH_VARARGS, "Fast O(n) L0 pruning"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_fast_l0", NULL, -1, Methods
};

PyMODINIT_FUNC PyInit__fast_l0(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
