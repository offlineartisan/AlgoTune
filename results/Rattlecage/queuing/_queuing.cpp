#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <algorithm>
#include <cmath>
#include <vector>

namespace {

static std::vector<float> g_inv_tau;
static std::vector<float> g_a;
static std::vector<float> g_lo;
static std::vector<float> g_hi;
static std::vector<float> g_rho_max;
static std::vector<float> g_lam_min;
static std::vector<float> g_gamma;

static inline double get_dbl(PyObject* o) {
    return PyFloat_CheckExact(o) ? PyFloat_AS_DOUBLE(o) : PyFloat_AsDouble(o);
}

// Read one Python list of floats sequentially with software prefetching (1 TLB stream!)
static inline void read_list_f32(PyObject** items, size_t n, float* __restrict__ out) {
    size_t i = 0;
    for (; i + 64 < n; ++i) {
        __builtin_prefetch(items[i + 64], 0, 0);
        out[i] = (float)PyFloat_AS_DOUBLE(items[i]);
    }
    for (; i < n; ++i) {
        out[i] = (float)PyFloat_AS_DOUBLE(items[i]);
    }
}

static PyObject* py_solve_queuing(PyObject* self, PyObject* arg) {
    if (!PyDict_Check(arg)) {
        PyErr_SetString(PyExc_TypeError, "problem must be a dict");
        return nullptr;
    }
    PyObject* o_w = PyDict_GetItemString(arg, "w_max");
    PyObject* o_d = PyDict_GetItemString(arg, "d_max");
    PyObject* o_q = PyDict_GetItemString(arg, "q_max");
    PyObject* o_l = PyDict_GetItemString(arg, "λ_min");
    PyObject* o_m = PyDict_GetItemString(arg, "μ_max");
    PyObject* o_g = PyDict_GetItemString(arg, "γ");
    if (!o_w || !o_d || !o_q || !o_l || !o_m || !o_g) {
        PyErr_SetString(PyExc_KeyError, "missing queuing keys");
        return nullptr;
    }

    double mu_max = get_dbl(o_m);

    auto to_fast = [](PyObject* obj, bool& owned) -> PyObject* {
        if (PyList_CheckExact(obj)) { owned = false; return obj; }
        owned = true;
        return PySequence_Fast(obj, "expected sequence");
    };
    bool ow_w, ow_d, ow_q, ow_l, ow_g;
    PyObject* fw = to_fast(o_w, ow_w);
    PyObject* fd = to_fast(o_d, ow_d);
    PyObject* fq = to_fast(o_q, ow_q);
    PyObject* fl = to_fast(o_l, ow_l);
    PyObject* fg = to_fast(o_g, ow_g);
    if (!fw || !fd || !fq || !fl || !fg) {
        if (ow_w) Py_XDECREF(fw);
        if (ow_d) Py_XDECREF(fd);
        if (ow_q) Py_XDECREF(fq);
        if (ow_l) Py_XDECREF(fl);
        if (ow_g) Py_XDECREF(fg);
        return nullptr;
    }

    Py_ssize_t n_ss = PyList_CheckExact(fg) ? PyList_GET_SIZE(fg) : PySequence_Fast_GET_SIZE(fg);
    size_t n = (size_t)n_ss;

    PyObject** pw = PyList_CheckExact(fw) ? ((PyListObject*)fw)->ob_item : PySequence_Fast_ITEMS(fw);
    PyObject** pd = PyList_CheckExact(fd) ? ((PyListObject*)fd)->ob_item : PySequence_Fast_ITEMS(fd);
    PyObject** pq = PyList_CheckExact(fq) ? ((PyListObject*)fq)->ob_item : PySequence_Fast_ITEMS(fq);
    PyObject** pl = PyList_CheckExact(fl) ? ((PyListObject*)fl)->ob_item : PySequence_Fast_ITEMS(fl);
    PyObject** pg = PyList_CheckExact(fg) ? ((PyListObject*)fg)->ob_item : PySequence_Fast_ITEMS(fg);

    if (g_inv_tau.size() < n) {
        g_inv_tau.resize(n);
        g_a.resize(n);
        g_lo.resize(n);
        g_hi.resize(n);
        g_rho_max.resize(n);
        g_lam_min.resize(n);
        g_gamma.resize(n);
    }

    float* __restrict__ inv_tau = g_inv_tau.data();
    float* __restrict__ a = g_a.data();
    float* __restrict__ lo = g_lo.data();
    float* __restrict__ hi = g_hi.data();
    float* __restrict__ rho_max = g_rho_max.data();
    float* __restrict__ lam_min = g_lam_min.data();
    float* __restrict__ gamma = g_gamma.data();

    // Read each list sequentially (1 stream at a time -> optimal TLB & L1/L2 prefetch!)
    read_list_f32(pw, n, inv_tau);   // temporarily holds w_max
    read_list_f32(pd, n, hi);        // temporarily holds d_max
    read_list_f32(pq, n, rho_max);   // temporarily holds q_max
    read_list_f32(pl, n, lam_min);
    read_list_f32(pg, n, gamma);

    if (ow_w) Py_DECREF(fw);
    if (ow_d) Py_DECREF(fd);
    if (ow_q) Py_DECREF(fq);
    if (ow_l) Py_DECREF(fl);
    if (ow_g) Py_DECREF(fg);

    // Pure AVX-512 vectorized preprocessing pass
    constexpr size_t CHUNK = 1024;
    double sum_lo = 0.0, sum_hi = 0.0, sum_base = 0.0, sum_a = 0.0;
    float max_s_hi = 0.0f;

    for (size_t base = 0; base < n; base += CHUNK) {
        size_t len = (base + CHUNK <= n) ? CHUNK : (n - base);
        float* __restrict__ p_it = inv_tau + base;
        float* __restrict__ p_a  = a + base;
        float* __restrict__ p_lo = lo + base;
        float* __restrict__ p_hi = hi + base;
        float* __restrict__ p_rm = rho_max + base;
        const float* __restrict__ p_lm = lam_min + base;
        const float* __restrict__ p_gm = gamma + base;

        float c_lo = 0.0f, c_hi = 0.0f, c_base = 0.0f, c_a = 0.0f;
        for (size_t j = 0; j < len; ++j) {
            float wv = p_it[j];
            float dv = p_hi[j];
            float tau = (wv < dv) ? wv : dv;
            float it = 1.0f / tau;
            float qm = p_rm[j];
            float rm = 2.0f / (1.0f + std::sqrt(1.0f + 4.0f / qm));
            float lm = p_lm[j];
            float gm = p_gm[j];
            float m1 = lm + it * 1.000004f;
            float m2 = lm / (rm * 0.999996f);
            float l_i = (m1 > m2) ? m1 : m2;
            float cap_i = it / (1.0f - rm);
            float h_i = (cap_i > l_i) ? cap_i : l_i;
            float a_i = std::sqrt(gm * it);

            p_it[j] = it;
            p_a[j]  = a_i;
            p_lo[j] = l_i;
            p_hi[j] = h_i;
            p_rm[j] = rm;

            c_lo += l_i;
            c_hi += h_i;
            c_base += it;
            c_a += a_i;
            float sh = (h_i - it) / a_i;
            if (sh > max_s_hi) max_s_hi = sh;
        }
        sum_lo += (double)c_lo;
        sum_hi += (double)c_hi;
        sum_base += (double)c_base;
        sum_a += (double)c_a;
    }

    npy_intp dims[1] = { n_ss };
    PyObject* mu_arr = PyArray_SimpleNew(1, dims, NPY_FLOAT);
    PyObject* lam_arr = PyArray_SimpleNew(1, dims, NPY_FLOAT);
    if (!mu_arr || !lam_arr) {
        Py_XDECREF(mu_arr); Py_XDECREF(lam_arr);
        return nullptr;
    }
    float* __restrict__ mu_out = (float*)PyArray_DATA((PyArrayObject*)mu_arr);
    float* __restrict__ lam_out = (float*)PyArray_DATA((PyArrayObject*)lam_arr);

    double obj = 0.0;
    double target = mu_max * (1.0 - 2e-6);

    if (sum_lo > mu_max) {
        float mv = (float)(mu_max / (double)n);
        for (size_t i = 0; i < n; ++i) {
            mu_out[i] = mv;
            float lm = lam_min[i];
            lam_out[i] = lm;
            obj += (double)gamma[i] * ((double)mv / (double)lm);
        }
    } else if (sum_hi <= target) {
        for (size_t base = 0; base < n; base += CHUNK) {
            size_t len = (base + CHUNK <= n) ? CHUNK : (n - base);
            float cobj = 0.0f;
            for (size_t j = 0; j < len; ++j) {
                size_t i = base + j;
                float m = hi[i];
                float l1 = rho_max[i] * m * 0.999996f;
                float l2 = m - inv_tau[i] * 1.000004f;
                float l = (l1 < l2) ? l1 : l2;
                float lm = lam_min[i];
                if (l < lm) l = lm;
                mu_out[i] = m;
                lam_out[i] = l;
                cobj += gamma[i] * (m / l);
            }
            obj += (double)cobj;
        }
    } else {
        double s_lo = 0.0;
        double s_hi = (double)max_s_hi;
        double s = (target - sum_base) / sum_a;
        if (s <= s_lo || s >= s_hi) s = 0.5 * (s_lo + s_hi);

        for (int iter = 0; iter < 12; ++iter) {
            float sf = (float)s;
            double f = 0.0, df = 0.0;
            for (size_t base = 0; base < n; base += CHUNK) {
                size_t len = (base + CHUNK <= n) ? CHUNK : (n - base);
                float cf = 0.0f, cdf = 0.0f;
                const float* __restrict__ p_it = inv_tau + base;
                const float* __restrict__ p_a  = a + base;
                const float* __restrict__ p_lo = lo + base;
                const float* __restrict__ p_hi = hi + base;
                for (size_t j = 0; j < len; ++j) {
                    float v = p_it[j] + p_a[j] * sf;
                    float cl = (v < p_lo[j]) ? p_lo[j] : ((v > p_hi[j]) ? p_hi[j] : v);
                    float act = (v > p_lo[j] && v < p_hi[j]) ? p_a[j] : 0.0f;
                    cf += cl;
                    cdf += act;
                }
                f += (double)cf;
                df += (double)cdf;
            }
            double diff = f - target;
            if (std::abs(diff) <= 1e-6 * target) break;
            if (diff < 0.0) s_lo = s;
            else s_hi = s;
            double s_next = (df > 0.0) ? (s - diff / df) : 0.5 * (s_lo + s_hi);
            if (s_next <= s_lo || s_next >= s_hi) s_next = 0.5 * (s_lo + s_hi);
            if (std::abs(s_next - s) <= 1e-6 * (1.0 + s)) { s = s_next; break; }
            s = s_next;
        }

        float sf = (float)s;
        for (size_t base = 0; base < n; base += CHUNK) {
            size_t len = (base + CHUNK <= n) ? CHUNK : (n - base);
            float cobj = 0.0f;
            for (size_t j = 0; j < len; ++j) {
                size_t i = base + j;
                float v = inv_tau[i] + a[i] * sf;
                float m = (v < lo[i]) ? lo[i] : ((v > hi[i]) ? hi[i] : v);
                float l1 = rho_max[i] * m * 0.999996f;
                float l2 = m - inv_tau[i] * 1.000004f;
                float l = (l1 < l2) ? l1 : l2;
                float lm = lam_min[i];
                if (l < lm) l = lm;
                mu_out[i] = m;
                lam_out[i] = l;
                cobj += gamma[i] * (m / l);
            }
            obj += (double)cobj;
        }
    }

    PyObject* out = PyDict_New();
    PyDict_SetItemString(out, "μ", mu_arr);
    PyDict_SetItemString(out, "λ", lam_arr);
    PyObject* py_obj = PyFloat_FromDouble(obj);
    PyDict_SetItemString(out, "objective", py_obj);
    Py_DECREF(mu_arr);
    Py_DECREF(lam_arr);
    Py_DECREF(py_obj);
    return out;
}

static PyMethodDef Methods[] = {
    {"solve_queuing", py_solve_queuing, METH_O, "Sequential-prefetch vectorized KKT solver for queuing"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef mod = {
    PyModuleDef_HEAD_INIT, "_queuing", nullptr, -1, Methods
};

} // namespace

PyMODINIT_FUNC PyInit__queuing(void) {
    import_array();
    return PyModule_Create(&mod);
}
