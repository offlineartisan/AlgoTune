#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <cstdint>
#include <vector>

struct Elem {
    Py_ssize_t idx;
    double val;
};

static inline void condat_finalize_and_write(
    std::vector<Elem> &v,
    std::vector<Elem> &v_tilde,
    double sum_v,
    double tau,
    double *out
) {
    // Step 2: Check v_tilde
    if (!v_tilde.empty()) {
        for (const auto &e : v_tilde) {
            if (e.val > tau) {
                v.push_back(e);
                sum_v += e.val;
                tau = (sum_v - 1.0) / (double)v.size();
            }
        }
    }
    // Step 3: Prune elements <= tau from v until fixed point
    while (true) {
        size_t w = 0;
        for (size_t i = 0; i < v.size(); ++i) {
            if (v[i].val > tau) {
                v[w++] = v[i];
            } else {
                sum_v -= v[i].val;
            }
        }
        if (w == v.size()) break;
        v.resize(w);
        if (w == 0) break;
        tau = (sum_v - 1.0) / (double)w;
    }
    // Recompute exact sum to eliminate any rounding drift
    if (!v.empty()) {
        double exact_sum = 0.0;
        for (const auto &e : v) exact_sum += e.val;
        tau = (exact_sum - 1.0) / (double)v.size();
        for (const auto &e : v) {
            double d = e.val - tau;
            if (d > 0.0) out[e.idx] = d;
        }
    }
}

static PyObject *py_project_simplex(PyObject *self, PyObject *arg) {
    if (PyList_CheckExact(arg)) {
        Py_ssize_t n = PyList_GET_SIZE(arg);
        npy_intp dims[1] = {n};
        PyObject *out_arr = PyArray_ZEROS(1, dims, NPY_DOUBLE, 0);
        if (!out_arr) return NULL;
        if (n == 0) return out_arr;

        double *out = (double *)PyArray_DATA((PyArrayObject *)out_arr);
        PyObject **items = ((PyListObject *)arg)->ob_item;

        double y0 = PyFloat_CheckExact(items[0]) ? PyFloat_AS_DOUBLE(items[0]) : PyFloat_AsDouble(items[0]);
        if (n == 1) {
            out[0] = 1.0;
            return out_arr;
        }

        std::vector<Elem> v, v_tilde;
        v.reserve(256);
        v_tilde.reserve(256);
        v.push_back({0, y0});
        double sum_v = y0;
        double tau = y0 - 1.0;

        for (Py_ssize_t i = 1; i < n; ++i) {
            PyObject *obj = items[i];
            double yi = PyFloat_CheckExact(obj) ? PyFloat_AS_DOUBLE(obj) : PyFloat_AsDouble(obj);
            if (yi > tau) {
                double new_sum = sum_v + yi;
                double new_tau = (new_sum - 1.0) / (double)(v.size() + 1);
                if (new_tau > yi - 1.0) {
                    v.push_back({i, yi});
                    sum_v = new_sum;
                    tau = new_tau;
                } else {
                    v_tilde.insert(v_tilde.end(), v.begin(), v.end());
                    v.clear();
                    v.push_back({i, yi});
                    sum_v = yi;
                    tau = yi - 1.0;
                }
            }
        }
        condat_finalize_and_write(v, v_tilde, sum_v, tau, out);
        return out_arr;
    }

    // Fallback for numpy array or generic sequence
    PyArrayObject *arr = (PyArrayObject *)PyArray_FROM_OTF(arg, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    if (!arr) return NULL;
    Py_ssize_t n = PyArray_SIZE(arr);
    const double *y = (const double *)PyArray_DATA(arr);
    npy_intp dims[1] = {n};
    PyObject *out_arr = PyArray_ZEROS(1, dims, NPY_DOUBLE, 0);
    if (!out_arr) {
        Py_DECREF(arr);
        return NULL;
    }
    if (n == 0) {
        Py_DECREF(arr);
        return out_arr;
    }
    double *out = (double *)PyArray_DATA((PyArrayObject *)out_arr);
    if (n == 1) {
        out[0] = 1.0;
        Py_DECREF(arr);
        return out_arr;
    }

    std::vector<Elem> v, v_tilde;
    v.reserve(256);
    v_tilde.reserve(256);
    v.push_back({0, y[0]});
    double sum_v = y[0];
    double tau = y[0] - 1.0;

    for (Py_ssize_t i = 1; i < n; ++i) {
        double yi = y[i];
        if (yi > tau) {
            double new_sum = sum_v + yi;
            double new_tau = (new_sum - 1.0) / (double)(v.size() + 1);
            if (new_tau > yi - 1.0) {
                v.push_back({i, yi});
                sum_v = new_sum;
                tau = new_tau;
            } else {
                v_tilde.insert(v_tilde.end(), v.begin(), v.end());
                v.clear();
                v.push_back({i, yi});
                sum_v = yi;
                tau = yi - 1.0;
            }
        }
    }
    condat_finalize_and_write(v, v_tilde, sum_v, tau, out);
    Py_DECREF(arr);
    return out_arr;
}

static PyMethodDef methods[] = {
    {"project_simplex", py_project_simplex, METH_O, "Fast O(n) single-pass Condat simplex projection"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_simplex_fast",
    NULL,
    -1,
    methods
};

PyMODINIT_FUNC PyInit__simplex_fast(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
