#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <vector>

static bool parse_2d(PyObject *obj, std::vector<double> &out, int &m, int &n) {
    if (PyList_CheckExact(obj)) {
        m = (int)PyList_GET_SIZE(obj);
        if (m == 0) { n = 0; out.clear(); return true; }
        PyObject *r0 = PyList_GET_ITEM(obj, 0);
        if (!PyList_CheckExact(r0)) goto fallback;
        n = (int)PyList_GET_SIZE(r0);
        out.resize((size_t)m * n);
        for (int i = 0; i < m; ++i) {
            PyObject *row = PyList_GET_ITEM(obj, i);
            PyObject **items = ((PyListObject *)row)->ob_item;
            double *dst = out.data() + (size_t)i * n;
            for (int j = 0; j < n; ++j) {
                PyObject *o = items[j];
                dst[j] = PyFloat_CheckExact(o) ? PyFloat_AS_DOUBLE(o) : PyFloat_AsDouble(o);
            }
        }
        return true;
    }
fallback:
    PyArrayObject *arr = (PyArrayObject *)PyArray_FROM_OTF(obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!arr) return false;
    m = (int)PyArray_DIM(arr, 0);
    n = (int)PyArray_DIM(arr, 1);
    out.resize((size_t)m * n);
    std::memcpy(out.data(), PyArray_DATA(arr), out.size() * sizeof(double));
    Py_DECREF(arr);
    return true;
}

static bool parse_1d(PyObject *obj, std::vector<double> &out) {
    if (PyList_CheckExact(obj)) {
        int n = (int)PyList_GET_SIZE(obj);
        out.resize(n);
        PyObject **items = ((PyListObject *)obj)->ob_item;
        for (int i = 0; i < n; ++i) {
            PyObject *o = items[i];
            out[i] = PyFloat_CheckExact(o) ? PyFloat_AS_DOUBLE(o) : PyFloat_AsDouble(o);
        }
        return true;
    }
    PyArrayObject *arr = (PyArrayObject *)PyArray_FROM_OTF(obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!arr) return false;
    int n = (int)PyArray_SIZE(arr);
    out.resize(n);
    std::memcpy(out.data(), PyArray_DATA(arr), (size_t)n * sizeof(double));
    Py_DECREF(arr);
    return true;
}

// Fast exact certified solver: returns (D, clicks, rev, total_rev) iff certified optimal == sum(B), else None.
static PyObject *fast_try_exact(PyObject *self, PyObject *args) {
    PyObject *P_obj, *R_obj, *B_obj, *c_obj, *T_obj;
    if (!PyArg_ParseTuple(args, "OOOOO", &P_obj, &R_obj, &B_obj, &c_obj, &T_obj)) return NULL;

    std::vector<double> P, R, B, c, T;
    int m = 0, n = 0;
    if (!parse_2d(P_obj, P, m, n) || !parse_1d(R_obj, R) || !parse_1d(B_obj, B) ||
        !parse_1d(c_obj, c) || !parse_1d(T_obj, T)) {
        return NULL;
    }
    if (m == 0 || n == 0) Py_RETURN_NONE;

    double totT = 0.0;
    for (int t = 0; t < n; ++t) totT += T[t];
    if (totT <= 0.0) Py_RETURN_NONE;

    double sumB = 0.0, sumc = 0.0;
    for (int i = 0; i < m; ++i) { sumB += B[i]; sumc += c[i]; }
    if (sumc > totT + 1e-9) Py_RETURN_NONE;

    // Step 1: O(mn) Proportional allocation check
    std::vector<double> pbar(m), w(m);
    double sum_w = 0.0;
    for (int i = 0; i < m; ++i) {
        const double *Pi = P.data() + (size_t)i * n;
        double s = 0.0;
        for (int t = 0; t < n; ++t) s += Pi[t] * T[t];
        pbar[i] = s / totT;
        double need = (R[i] * pbar[i] > 1e-30) ? (B[i] / (R[i] * pbar[i])) : 1e300;
        w[i] = std::max(c[i], need);
        sum_w += w[i];
    }

    npy_intp d_dims[2] = {m, n};
    npy_intp m_dims[1] = {m};

    if (sum_w <= totT * (1.0 - 1e-12)) {
        PyArrayObject *D_arr = (PyArrayObject *)PyArray_SimpleNew(2, d_dims, NPY_DOUBLE);
        PyArrayObject *cl_arr = (PyArrayObject *)PyArray_SimpleNew(1, m_dims, NPY_DOUBLE);
        PyArrayObject *rv_arr = (PyArrayObject *)PyArray_SimpleNew(1, m_dims, NPY_DOUBLE);
        if (!D_arr || !cl_arr || !rv_arr) {
            Py_XDECREF(D_arr); Py_XDECREF(cl_arr); Py_XDECREF(rv_arr);
            return NULL;
        }
        double *D = (double *)PyArray_DATA(D_arr);
        double *cl = (double *)PyArray_DATA(cl_arr);
        double *rv = (double *)PyArray_DATA(rv_arr);
        double inv_totT = 1.0 / totT;
        double tot_rev = 0.0;
        for (int i = 0; i < m; ++i) {
            double wi = w[i] * inv_totT;
            double *Di = D + (size_t)i * n;
            const double *Pi = P.data() + (size_t)i * n;
            double clicks = 0.0;
            for (int t = 0; t < n; ++t) {
                double val = wi * T[t];
                Di[t] = val;
                clicks += Pi[t] * val;
            }
            cl[i] = clicks;
            double rvi = std::min(R[i] * clicks, B[i]);
            rv[i] = rvi;
            tot_rev += rvi;
        }
        if (tot_rev >= sumB * (1.0 - 1e-9)) {
            return Py_BuildValue("(NNNd)", D_arr, cl_arr, rv_arr, tot_rev);
        }
        Py_DECREF(D_arr); Py_DECREF(cl_arr); Py_DECREF(rv_arr);
    }

    // Step 2: O(mn log n) Greedy High-CTR Slot Allocation to certify sum(B)
    // Order ads by highest click-deficit ratio first
    std::vector<int> ad_order(m);
    std::iota(ad_order.begin(), ad_order.end(), 0);
    std::vector<double> ratio(m);
    for (int i = 0; i < m; ++i) {
        double need = (R[i] * pbar[i] > 1e-30) ? (B[i] / (R[i] * pbar[i])) : 1e300;
        ratio[i] = need / std::max(c[i], 1.0);
    }
    std::sort(ad_order.begin(), ad_order.end(), [&](int a, int b) { return ratio[a] > ratio[b]; });

    std::vector<double> remT = T;
    std::vector<double> Dvec((size_t)m * n, 0.0);
    std::vector<double> disp(m, 0.0), clicks(m, 0.0);
    std::vector<int> slot_order(n);
    std::iota(slot_order.begin(), slot_order.end(), 0);

    // Phase A: satisfy click requirements B[i]/R[i] greedily from best CTR slots
    bool ok = true;
    for (int i : ad_order) {
        const double *Pi = P.data() + (size_t)i * n;
        double req_k = B[i] / std::max(R[i], 1e-30);
        // Sort slots by P[i, t] descending
        std::sort(slot_order.begin(), slot_order.end(), [&](int a, int b) { return Pi[a] > Pi[b]; });
        for (int t : slot_order) {
            if (req_k <= 1e-12) break;
            if (remT[t] <= 1e-12 || Pi[t] <= 0.0) continue;
            double take = std::min(remT[t], req_k / Pi[t]);
            Dvec[(size_t)i * n + t] += take;
            remT[t] -= take;
            disp[i] += take;
            double ck = take * Pi[t];
            clicks[i] += ck;
            req_k -= ck;
        }
        if (req_k > 1e-7 * (B[i] / std::max(R[i], 1e-30))) {
            ok = false;
            break;
        }
    }

    // Phase B: satisfy remaining minimum display requirements c[i] from any remaining traffic
    if (ok) {
        int t_ptr = 0;
        for (int i = 0; i < m; ++i) {
            double rem_c = c[i] - disp[i];
            while (rem_c > 1e-12 && t_ptr < n) {
                if (remT[t_ptr] <= 1e-12) { t_ptr++; continue; }
                double take = std::min(remT[t_ptr], rem_c);
                Dvec[(size_t)i * n + t_ptr] += take;
                remT[t_ptr] -= take;
                disp[i] += take;
                clicks[i] += take * P[(size_t)i * n + t_ptr];
                rem_c -= take;
            }
            if (rem_c > 1e-7) { ok = false; break; }
        }
    }

    if (ok) {
        double tot_rev = 0.0;
        std::vector<double> rev(m);
        for (int i = 0; i < m; ++i) {
            rev[i] = std::min(R[i] * clicks[i], B[i]);
            tot_rev += rev[i];
        }
        if (tot_rev >= sumB * (1.0 - 1e-9)) {
            PyArrayObject *D_arr = (PyArrayObject *)PyArray_SimpleNew(2, d_dims, NPY_DOUBLE);
            PyArrayObject *cl_arr = (PyArrayObject *)PyArray_SimpleNew(1, m_dims, NPY_DOUBLE);
            PyArrayObject *rv_arr = (PyArrayObject *)PyArray_SimpleNew(1, m_dims, NPY_DOUBLE);
            if (!D_arr || !cl_arr || !rv_arr) {
                Py_XDECREF(D_arr); Py_XDECREF(cl_arr); Py_XDECREF(rv_arr);
                return NULL;
            }
            std::memcpy(PyArray_DATA(D_arr), Dvec.data(), Dvec.size() * sizeof(double));
            std::memcpy(PyArray_DATA(cl_arr), clicks.data(), clicks.size() * sizeof(double));
            std::memcpy(PyArray_DATA(rv_arr), rev.data(), rev.size() * sizeof(double));
            return Py_BuildValue("(NNNd)", D_arr, cl_arr, rv_arr, tot_rev);
        }
    }

    Py_RETURN_NONE;
}

static PyMethodDef Methods[] = {
    {"try_exact", fast_try_exact, METH_VARARGS, "Fast certified optimal advertising solver"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_fast_ad", NULL, -1, Methods
};

PyMODINIT_FUNC PyInit__fast_ad(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
