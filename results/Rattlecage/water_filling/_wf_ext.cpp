#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>

static PyObject *k_alpha, *k_P_total, *k_x, *k_Capacity;
static PyObject *zero_float;

static inline double find_water_level_linear(double *work, int n, double P_total) {
    /*
     * Exact O(n) selection for water level w such that:
     *   sum_{i=0}^{n-1} max(0, w - a_i) = P_total
     * Maintain active range [lo, hi) in work[], plus committed elements < work[lo..hi)
     * with count acc_cnt and sum acc_sum.
     */
    int lo = 0, hi = n;
    int acc_cnt = 0;
    double acc_sum = 0.0;

    while (lo < hi) {
        int len = hi - lo;
        if (len <= 16) {
            std::sort(work + lo, work + hi);
            for (int i = lo; i < hi; i++) {
                double a = work[i];
                if (acc_cnt > 0) {
                    double w = (P_total + acc_sum) / (double)acc_cnt;
                    if (w <= a) return w;
                }
                acc_sum += a;
                acc_cnt++;
            }
            return (P_total + acc_sum) / (double)acc_cnt;
        }

        /* Median-of-3 pivot */
        int mid = lo + (len >> 1);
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

        /* 3-way partition: [lo, lt) < pivot, [lt, gt) == pivot, [gt, hi) > pivot */
        int lt = lo, i = lo, gt = hi;
        double sum_lt = 0.0;
        while (i < gt) {
            double v = work[i];
            if (v < pivot) {
                sum_lt += v;
                work[i] = work[lt];
                work[lt] = v;
                lt++;
                i++;
            } else if (v > pivot) {
                gt--;
                work[i] = work[gt];
                work[gt] = v;
            } else {
                i++;
            }
        }

        int cnt_lt = lt - lo;
        int new_cnt = acc_cnt + cnt_lt;
        double new_sum = acc_sum + sum_lt;

        if (new_cnt > 0 && (P_total + new_sum) <= pivot * (double)new_cnt) {
            /* Water level <= pivot, strictly within [lo, lt) (or already satisfied by acc) */
            if (cnt_lt == 0) {
                return (P_total + acc_sum) / (double)acc_cnt;
            }
            hi = lt;
        } else {
            /* All elements < pivot are active. What about == pivot?
             * Since w > pivot, all elements == pivot are ALSO strictly < w, hence active! */
            int cnt_eq = gt - lt;
            acc_cnt = new_cnt + cnt_eq;
            acc_sum = new_sum + pivot * (double)cnt_eq;
            lo = gt;
        }
    }
    return (P_total + acc_sum) / (double)acc_cnt;
}

static PyObject *solve_wf(PyObject *self, PyObject *problem) {
    PyObject *alpha_obj = PyDict_GetItem(problem, k_alpha);
    PyObject *ptot_obj = PyDict_GetItem(problem, k_P_total);
    if (!alpha_obj || !ptot_obj) {
        PyErr_SetString(PyExc_KeyError, "Missing alpha or P_total");
        return NULL;
    }
    double P_total = PyFloat_CheckExact(ptot_obj) ? PyFloat_AS_DOUBLE(ptot_obj) : PyFloat_AsDouble(ptot_obj);

    PyObject *seq = NULL;
    int is_list = PyList_CheckExact(alpha_obj);
    Py_ssize_t n;
    if (is_list) {
        n = PyList_GET_SIZE(alpha_obj);
    } else {
        seq = PySequence_Fast(alpha_obj, "alpha must be sequence");
        if (!seq) return NULL;
        n = PySequence_Fast_GET_SIZE(seq);
    }

    if (n == 0 || !(P_total > 0.0)) {
        Py_XDECREF(seq);
        PyObject *xlist = PyList_New(n);
        for (Py_ssize_t i = 0; i < n; i++) PyList_SET_ITEM(xlist, i, PyFloat_FromDouble(NAN));
        PyObject *res = PyDict_New();
        PyDict_SetItem(res, k_x, xlist); Py_DECREF(xlist);
        PyObject *cap = PyFloat_FromDouble(NAN);
        PyDict_SetItem(res, k_Capacity, cap); Py_DECREF(cap);
        return res;
    }

    double stack_alpha[4096];
    double stack_work[4096];
    double *alpha = (n <= 4096) ? stack_alpha : (double *)malloc((size_t)n * sizeof(double));
    double *work = (n <= 4096) ? stack_work : (double *)malloc((size_t)n * sizeof(double));
    if (!alpha || !work) {
        if (alpha && alpha != stack_alpha) free(alpha);
        if (work && work != stack_work) free(work);
        Py_XDECREF(seq);
        return PyErr_NoMemory();
    }

    int invalid = 0;
    if (is_list) {
        for (Py_ssize_t i = 0; i < n; i++) {
            PyObject *item = PyList_GET_ITEM(alpha_obj, i);
            double v = PyFloat_CheckExact(item) ? PyFloat_AS_DOUBLE(item) : PyFloat_AsDouble(item);
            if (!(v > 0.0)) { invalid = 1; break; }
            alpha[i] = v;
            work[i] = v;
        }
    } else {
        PyObject **items = PySequence_Fast_ITEMS(seq);
        for (Py_ssize_t i = 0; i < n; i++) {
            PyObject *item = items[i];
            double v = PyFloat_CheckExact(item) ? PyFloat_AS_DOUBLE(item) : PyFloat_AsDouble(item);
            if (!(v > 0.0)) { invalid = 1; break; }
            alpha[i] = v;
            work[i] = v;
        }
        Py_DECREF(seq);
    }

    if (invalid) {
        if (alpha != stack_alpha) free(alpha);
        if (work != stack_work) free(work);
        PyObject *xlist = PyList_New(n);
        for (Py_ssize_t i = 0; i < n; i++) PyList_SET_ITEM(xlist, i, PyFloat_FromDouble(NAN));
        PyObject *res = PyDict_New();
        PyDict_SetItem(res, k_x, xlist); Py_DECREF(xlist);
        PyObject *cap = PyFloat_FromDouble(NAN);
        PyDict_SetItem(res, k_Capacity, cap); Py_DECREF(cap);
        return res;
    }

    double w = find_water_level_linear(work, (int)n, P_total);

    /* Compute x_i = max(0, w - alpha_i) and exact budget check */
    double sum_x = 0.0;
    for (Py_ssize_t i = 0; i < n; i++) {
        double xi = w - alpha[i];
        if (xi > 0.0) {
            work[i] = xi;
            sum_x += xi;
        } else {
            work[i] = 0.0;
        }
    }

    double scale = (sum_x > 0.0) ? (P_total / sum_x) : 1.0;
    int need_scale = fabs(scale - 1.0) > 1e-14;

    PyObject *xlist = PyList_New(n);
    double capacity = 0.0;
    double log_w = log(w);

    if (!need_scale) {
        for (Py_ssize_t i = 0; i < n; i++) {
            double xi = work[i];
            if (xi > 0.0) {
                PyList_SET_ITEM(xlist, i, PyFloat_FromDouble(xi));
                capacity += log_w;
            } else {
                Py_INCREF(zero_float);
                PyList_SET_ITEM(xlist, i, zero_float);
                capacity += log(alpha[i]);
            }
        }
    } else {
        for (Py_ssize_t i = 0; i < n; i++) {
            double xi = work[i];
            if (xi > 0.0) {
                xi *= scale;
                PyList_SET_ITEM(xlist, i, PyFloat_FromDouble(xi));
                capacity += log(alpha[i] + xi);
            } else {
                Py_INCREF(zero_float);
                PyList_SET_ITEM(xlist, i, zero_float);
                capacity += log(alpha[i]);
            }
        }
    }

    if (alpha != stack_alpha) free(alpha);
    if (work != stack_work) free(work);

    PyObject *res = PyDict_New();
    PyDict_SetItem(res, k_x, xlist); Py_DECREF(xlist);
    PyObject *cap = PyFloat_FromDouble(capacity);
    PyDict_SetItem(res, k_Capacity, cap); Py_DECREF(cap);
    return res;
}

static PyMethodDef methods[] = {
    {"solve", solve_wf, METH_O, "Solve water filling in O(n) time"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_wf_ext", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__wf_ext(void) {
    PyObject *m = PyModule_Create(&moduledef);
    if (!m) return NULL;
    k_alpha = PyUnicode_InternFromString("alpha");
    k_P_total = PyUnicode_InternFromString("P_total");
    k_x = PyUnicode_InternFromString("x");
    k_Capacity = PyUnicode_InternFromString("Capacity");
    zero_float = PyFloat_FromDouble(0.0);
    return m;
}
