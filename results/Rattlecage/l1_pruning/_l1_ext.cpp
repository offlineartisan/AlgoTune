#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <math.h>
#include <stdlib.h>
#include <algorithm>

static PyObject *k_v, *k_k, *k_solution;

/* Cached reusable buffers to eliminate 3.8MB+ page faults across repeated calls */
static double *g_work = NULL;
static Py_ssize_t g_work_cap = 0;
static PyArrayObject *g_out_arr = NULL;
static Py_ssize_t g_out_n = -1;

static inline double find_theta_exact(double *work, Py_ssize_t n, double z) {
    Py_ssize_t lo = 0, hi = n;
    Py_ssize_t acc_cnt = 0;
    double acc_sum = 0.0;
    bool has_cand = false;
    double cand_theta = 0.0;

    while (lo < hi) {
        Py_ssize_t len = hi - lo;
        if (len <= 32) {
            std::sort(work + lo, work + hi, [](double a, double b) { return a > b; });
            double cs = acc_sum;
            for (Py_ssize_t i = lo; i < hi; i++) {
                cs += work[i];
                Py_ssize_t j = acc_cnt + (i - lo);
                double th = (cs - z) / (double)(j + 1);
                if (work[i] < th) {
                    return th;
                }
            }
            return has_cand ? cand_theta : 0.0;
        }

        Py_ssize_t mid = lo + (len >> 1);
        double a = work[lo], b = work[mid], c = work[hi - 1];
        double pivot;
        if (a < b) {
            if (b < c) pivot = b;
            else if (a < c) pivot = c;
            else pivot = a;
        } else {
            if (a < c) pivot = a;
            else if (b < c) pivot = c;
            else pivot = b;
        }

        Py_ssize_t gt = lo, i = lo, eq_end = hi;
        double sum_gt = 0.0;
        while (i < eq_end) {
            double v = work[i];
            if (v > pivot) {
                sum_gt += v;
                work[i] = work[gt];
                work[gt] = v;
                gt++;
                i++;
            } else if (v < pivot) {
                eq_end--;
                work[i] = work[eq_end];
                work[eq_end] = v;
            } else {
                i++;
            }
        }

        Py_ssize_t cnt_gt = gt - lo;
        Py_ssize_t j_p = acc_cnt + cnt_gt;
        double cs_p = acc_sum + sum_gt + pivot;
        double th_p = (cs_p - z) / (double)(j_p + 1);

        if (pivot < th_p) {
            has_cand = true;
            cand_theta = th_p;
            if (cnt_gt == 0) return th_p;
            hi = gt;
        } else {
            Py_ssize_t cnt_eq = eq_end - gt;
            acc_cnt += cnt_gt + cnt_eq;
            acc_sum += sum_gt + pivot * (double)cnt_eq;
            lo = eq_end;
        }
    }
    return has_cand ? cand_theta : 0.0;
}

static PyObject *solve_l1(PyObject *self, PyObject *problem) {
    PyObject *v_obj = PyDict_GetItem(problem, k_v);
    PyObject *k_obj = PyDict_GetItem(problem, k_k);
    if (!v_obj || !k_obj) {
        PyErr_SetString(PyExc_KeyError, "Missing v or k");
        return NULL;
    }
    double z = PyFloat_CheckExact(k_obj) ? PyFloat_AS_DOUBLE(k_obj) : PyFloat_AsDouble(k_obj);

    Py_ssize_t n;
    int is_list = PyList_CheckExact(v_obj);
    PyObject *seq = NULL;
    if (is_list) {
        n = PyList_GET_SIZE(v_obj);
    } else {
        seq = PySequence_Fast(v_obj, "v");
        if (!seq) return NULL;
        n = PySequence_Fast_GET_SIZE(seq);
    }

    if (g_out_n != n || !g_out_arr) {
        Py_XDECREF(g_out_arr);
        npy_intp dims[1] = {n};
        g_out_arr = (PyArrayObject *)PyArray_SimpleNew(1, dims, NPY_DOUBLE);
        if (!g_out_arr) { Py_XDECREF(seq); g_out_n = -1; return NULL; }
        g_out_n = n;
    }
    double * __restrict__ v = (double *)PyArray_DATA(g_out_arr);

    if (n == 0) {
        Py_XDECREF(seq);
        PyObject *res = PyDict_New();
        PyDict_SetItem(res, k_solution, (PyObject *)g_out_arr);
        return res;
    }

    if (n > g_work_cap) {
        double *nw = (double *)realloc(g_work, (size_t)n * sizeof(double));
        if (!nw) { Py_XDECREF(seq); return PyErr_NoMemory(); }
        g_work = nw;
        g_work_cap = n;
    }
    double * __restrict__ work = g_work;

    double total_abs = 0.0;
    if (is_list) {
        PyObject **items = ((PyListObject *)v_obj)->ob_item;
        for (Py_ssize_t i = 0; i < n; i++) {
            PyObject *item = items[i];
            double x = PyFloat_CheckExact(item) ? PyFloat_AS_DOUBLE(item) : PyFloat_AsDouble(item);
            v[i] = x;
            double ax = fabs(x);
            work[i] = ax;
            total_abs += ax;
        }
    } else {
        PyObject **items = PySequence_Fast_ITEMS(seq);
        for (Py_ssize_t i = 0; i < n; i++) {
            double x = PyFloat_AsDouble(items[i]);
            v[i] = x;
            double ax = fabs(x);
            work[i] = ax;
            total_abs += ax;
        }
        Py_DECREF(seq);
    }

    if (total_abs > z) {
        double theta = find_theta_exact(work, n, z);
        if (theta > 0.0) {
            for (Py_ssize_t i = 0; i < n; i++) {
                double x = v[i];
                if (x > theta) v[i] = x - theta;
                else if (x < -theta) v[i] = x + theta;
                else v[i] = 0.0;
            }
        }
    }

    PyObject *res = PyDict_New();
    PyDict_SetItem(res, k_solution, (PyObject *)g_out_arr);
    return res;
}

static PyMethodDef methods[] = {
    {"solve", solve_l1, METH_O, "Exact O(n) L1 pruning with buffer reuse"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_l1_ext", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__l1_ext(void) {
    import_array();
    PyObject *m = PyModule_Create(&moduledef);
    if (!m) return NULL;
    k_v = PyUnicode_InternFromString("v");
    k_k = PyUnicode_InternFromString("k");
    k_solution = PyUnicode_InternFromString("solution");
    return m;
}
