#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <dlfcn.h>
#include <complex>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <vector>
#include <algorithm>

using cpx = std::complex<double>;
using ilp64 = int64_t;

// Function pointers to NumPy's OWN ILP64 LAPACK (guarantees bit-exact match with np.roots!)
typedef void (*dgebal64_fn)(const char *job, const ilp64 *n, double *a, const ilp64 *lda,
                            ilp64 *ilo, ilp64 *ihi, double *scale, ilp64 *info);
typedef void (*dhseqr64_fn)(const char *job, const char *compz, const ilp64 *n,
                            const ilp64 *ilo, const ilp64 *ihi, double *h, const ilp64 *ldh,
                            double *wr, double *wi, double *z, const ilp64 *ldz,
                            double *work, const ilp64 *lwork, ilp64 *info);
typedef void (*set_threads64_fn)(int num_threads);
typedef int (*get_threads64_fn)(void);

static dgebal64_fn p_dgebal64 = nullptr;
static dhseqr64_fn p_dhseqr64 = nullptr;
static set_threads64_fn p_set_threads64 = nullptr;
static get_threads64_fn p_get_threads64 = nullptr;
static void *g_lib_handle = nullptr;

static bool init_numpy_lapack(const char *lib_path) {
    if (p_dgebal64 && p_dhseqr64) return true;
    g_lib_handle = dlopen(lib_path, RTLD_LAZY | RTLD_NOLOAD);
    if (!g_lib_handle) g_lib_handle = dlopen(lib_path, RTLD_LAZY);
    if (!g_lib_handle) return false;
    p_dgebal64 = (dgebal64_fn)dlsym(g_lib_handle, "dgebal64_");
    p_dhseqr64 = (dhseqr64_fn)dlsym(g_lib_handle, "dhseqr64_");
    p_set_threads64 = (set_threads64_fn)dlsym(g_lib_handle, "openblas_set_num_threads64_");
    p_get_threads64 = (get_threads64_fn)dlsym(g_lib_handle, "openblas_get_num_threads64_");
    return p_dgebal64 && p_dhseqr64;
}

static bool aberth_small(int n, const double *a_asc, std::vector<double> &real_roots) {
    if (n == 1) { real_roots.push_back(-a_asc[0] / a_asc[1]); return true; }
    if (n == 2) {
        double a = a_asc[2], b = a_asc[1], c = a_asc[0];
        double disc = b * b - 4.0 * a * c;
        if (disc >= 0.0) {
            double sd = std::sqrt(disc);
            real_roots.push_back((-b + sd) / (2.0 * a));
            real_roots.push_back((-b - sd) / (2.0 * a));
        } else {
            real_roots.push_back(-b / (2.0 * a));
            real_roots.push_back(-b / (2.0 * a));
        }
        return true;
    }
    double max_c = 0.0;
    for (int i = 0; i <= n; ++i) max_c = std::max(max_c, std::fabs(a_asc[i]));
    if (max_c == 0.0) return false;
    double p[24];
    double inv_max = 1.0 / max_c;
    for (int i = 0; i <= n; ++i) p[i] = a_asc[i] * inv_max;

    double r = std::min(2.0, 1.0 + max_c / std::fabs(a_asc[n]));
    cpx roots[24];
    const double TWO_PI = 6.28318530717958647692;
    for (int k = 0; k < n; ++k) {
        double ang = TWO_PI * ((double)k / (double)n) + 0.1234567;
        roots[k] = cpx(r * std::cos(ang), r * std::sin(ang));
    }

    uint8_t done[24] = {};
    int rem = n;
    for (int it = 0; it < 120 && rem > 0; ++it) {
        for (int i = 0; i < n; ++i) {
            if (done[i]) continue;
            cpx z = roots[i];
            cpx pv(p[n], 0.0), dpv(0.0, 0.0);
            for (int k = n - 1; k >= 0; --k) { dpv = dpv * z + pv; pv = pv * z + p[k]; }
            if (std::abs(pv) < 1e-15) { done[i] = 1; --rem; continue; }
            if (std::abs(dpv) == 0.0) { roots[i] += cpx(1e-7, 1e-7); continue; }
            cpx ns = pv / dpv;
            cpx S(0.0, 0.0);
            for (int j = 0; j < n; ++j) {
                if (j == i) continue;
                cpx diff = z - roots[j];
                double d2 = std::norm(diff);
                if (d2 > 0.0) S += cpx(diff.real() / d2, -diff.imag() / d2);
            }
            cpx denom = cpx(1.0, 0.0) - ns * S;
            if (std::norm(denom) == 0.0) continue;
            cpx delta = ns / denom;
            if (!std::isfinite(delta.real()) || !std::isfinite(delta.imag())) return false;
            roots[i] = z - delta;
            if (std::abs(delta) <= 1e-14 * std::max(1.0, std::abs(z))) { done[i] = 1; --rem; }
        }
    }
    if (rem > 0) return false;
    for (int i = 0; i < n; ++i) real_roots.push_back(roots[i].real());
    return true;
}

static bool hessenberg_companion_roots_64(int n_int, const double *desc, std::vector<double> &real_roots) {
    if (!p_dgebal64 || !p_dhseqr64) return false;
    ilp64 n = (ilp64)n_int;

    std::vector<double> H((size_t)n * n, 0.0);
    double inv_p0 = -1.0 / desc[0];
    for (ilp64 j = 0; j < n; ++j) {
        H[(size_t)j * n + 0] = desc[j + 1] * inv_p0;
        if (j + 1 < n) H[(size_t)j * n + (j + 1)] = 1.0;
    }

    int prev_threads = p_get_threads64 ? p_get_threads64() : 1;
    if (p_set_threads64 && prev_threads != 1) p_set_threads64(1);

    char job_bal = 'B';
    ilp64 ilo = 1, ihi = n, info = 0;
    std::vector<double> scale(n);
    p_dgebal64(&job_bal, &n, H.data(), &n, &ilo, &ihi, scale.data(), &info);
    if (info != 0) {
        if (p_set_threads64 && prev_threads != 1) p_set_threads64(prev_threads);
        return false;
    }

    // Companion matrix is ALREADY upper Hessenberg (even after dgebal)!
    // Skip dgehrd64_ completely and call dhseqr64_ directly!
    char job_qr = 'E', compz = 'N';
    std::vector<double> wr(n), wi(n);
    double z_dummy = 0.0, wkopt = 0.0;
    ilp64 ldz = 1, lwork = -1;
    p_dhseqr64(&job_qr, &compz, &n, &ilo, &ihi, H.data(), &n, wr.data(), wi.data(),
               &z_dummy, &ldz, &wkopt, &lwork, &info);
    lwork = std::max((ilp64)wkopt, n * 16);
    std::vector<double> work(lwork);
    p_dhseqr64(&job_qr, &compz, &n, &ilo, &ihi, H.data(), &n, wr.data(), wi.data(),
               &z_dummy, &ldz, work.data(), &lwork, &info);

    if (p_set_threads64 && prev_threads != 1) p_set_threads64(prev_threads);
    if (info != 0) return false;

    for (ilp64 i = 0; i < n; ++i) real_roots.push_back(wr[i]);
    return true;
}

static PyObject *init_lapack(PyObject *self, PyObject *arg) {
    const char *path = PyUnicode_AsUTF8(arg);
    if (!path) return NULL;
    if (init_numpy_lapack(path)) Py_RETURN_TRUE;
    Py_RETURN_FALSE;
}

static PyObject *solve_poly_real(PyObject *self, PyObject *coeffs_obj) {
    if (!PyList_Check(coeffs_obj) && !PyTuple_Check(coeffs_obj)) Py_RETURN_NONE;
    Py_ssize_t len = PySequence_Fast_GET_SIZE(coeffs_obj);
    std::vector<double> desc(len);
    for (Py_ssize_t i = 0; i < len; ++i) {
        PyObject *item = PyList_Check(coeffs_obj) ? PyList_GET_ITEM(coeffs_obj, i) : PyTuple_GET_ITEM(coeffs_obj, i);
        desc[i] = PyFloat_AsDouble(item);
    }
    if (PyErr_Occurred()) return NULL;

    Py_ssize_t first = 0;
    while (first < len && desc[first] == 0.0) ++first;
    if (first >= len - 1) return PyList_New(0);

    Py_ssize_t last = len - 1;
    int zero_roots = 0;
    while (last > first && desc[last] == 0.0) { --last; ++zero_roots; }

    int deg = (int)(last - first);
    std::vector<double> real_roots;
    real_roots.reserve((size_t)deg + zero_roots);

    bool ok = false;
    if (deg <= 18) {
        double a_asc[24];
        for (int i = 0; i <= deg; ++i) a_asc[i] = desc[last - i];
        ok = aberth_small(deg, a_asc, real_roots);
    }
    if (!ok) {
        real_roots.clear();
        ok = hessenberg_companion_roots_64(deg, desc.data() + first, real_roots);
    }
    if (!ok) Py_RETURN_NONE;

    for (int i = 0; i < zero_roots; ++i) real_roots.push_back(0.0);
    std::sort(real_roots.begin(), real_roots.end(), std::greater<double>());

    PyObject *out = PyList_New((Py_ssize_t)real_roots.size());
    for (size_t i = 0; i < real_roots.size(); ++i) {
        PyList_SET_ITEM(out, (Py_ssize_t)i, PyFloat_FromDouble(real_roots[i]));
    }
    return out;
}

static PyMethodDef PolyMethods[] = {
    {"init_lapack", init_lapack, METH_O, "Bind NumPy's ILP64 LAPACK library."},
    {"solve_poly_real", solve_poly_real, METH_O, "Fast direct Hessenberg QR / Aberth polynomial root finder."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef polymodule = {
    PyModuleDef_HEAD_INIT,
    "_polyreal_ext",
    NULL,
    -1,
    PolyMethods
};

PyMODINIT_FUNC PyInit__polyreal_ext(void) {
    return PyModule_Create(&polymodule);
}
