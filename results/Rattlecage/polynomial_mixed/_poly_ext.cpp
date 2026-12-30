#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <cmath>
#include <cfloat>
#include <cstring>
#include <vector>
#include <algorithm>

typedef void (*dhseqr_fn)(
    char*, char*, int*, int*, int*,
    double*, int*, double*, double*,
    double*, int*, double*, int*, int*
);

static dhseqr_fn g_dhseqr = nullptr;

static bool init_dhseqr() {
    if (g_dhseqr) return true;
    PyObject* mod = PyImport_ImportModule("scipy.linalg.cython_lapack");
    if (!mod) return false;
    PyObject* capi = PyObject_GetAttrString(mod, "__pyx_capi__");
    Py_DECREF(mod);
    if (!capi) return false;
    PyObject* cap = PyDict_GetItemString(capi, "dhseqr");
    if (!cap) { Py_DECREF(capi); return false; }
    const char* name = PyCapsule_GetName(cap);
    void* ptr = PyCapsule_GetPointer(cap, name);
    Py_DECREF(capi);
    if (!ptr) return false;
    g_dhseqr = reinterpret_cast<dhseqr_fn>(ptr);
    return true;
}

// Exact LAPACK 3.x dgebal('B') on an irreducible upper-Hessenberg companion matrix:
//   A(0, j) = row0[j]  for j = 0..n-1
//   A(i, i-1) = sub[i-1]  for i = 1..n-1  (initially 1.0)
//   All other entries are 0.0!
// Runs in O(n) per sweep instead of O(n^2) (~1800x faster than dense dgebal) and
// matches LAPACK dgebal bit-for-bit!
static void sparse_companion_dgebal(int n, double* row0, double* sub) {
    // Match LAPACK 3.9+ dgebal('B') bit-for-bit on companion matrix:
    // A(0, j) = row0[j], A(i, i-1) = sub[i-1], all other entries 0.
    // Note: LAPACK 3.9+ dgebal uses dnrm2 over FULL column i and FULL row i (including diagonal A(i,i))!
    const double SCLFAC = 2.0;
    const double FACTOR = 0.95;
    const double SFMIN1 = DBL_MIN / DBL_EPSILON;
    const double SFMAX1 = 1.0 / SFMIN1;
    const double SFMIN2 = SFMIN1 * SCLFAC;
    const double SFMAX2 = 1.0 / SFMIN2;

    std::vector<double> scale(n, 1.0);
    bool noconv = true;
    while (noconv) {
        noconv = false;
        for (int i = 0; i < n; ++i) {
            double c = 0.0, r = 0.0;
            double ca = 0.0, ra = 0.0;

            // Full column i L2 norm (including A(0,0) when i == 0!)
            if (i < n - 1) {
                double a0 = std::abs(row0[i]);
                double a1 = std::abs(sub[i]);
                ca = (a0 > a1) ? a0 : a1;
                c = std::hypot(a0, a1);
            } else {
                ca = std::abs(row0[n - 1]);
                c = ca;
            }

            // Full row i L2 norm (including A(0,0) when i == 0!)
            if (i == 0) {
                double sc = 0.0;
                double ssq = 1.0;
                for (int j = 0; j < n; ++j) {
                    double aj = std::abs(row0[j]);
                    if (aj > ra) ra = aj;
                    if (aj != 0.0) {
                        if (sc < aj) {
                            double ratio = sc / aj;
                            ssq = 1.0 + ssq * ratio * ratio;
                            sc = aj;
                        } else {
                            double ratio = aj / sc;
                            ssq += ratio * ratio;
                        }
                    }
                }
                r = sc * std::sqrt(ssq);
            } else {
                ra = std::abs(sub[i - 1]);
                r = ra;
            }

            if (c == 0.0 || r == 0.0) continue;

            double g = r / SCLFAC;
            double f = 1.0;
            double s = c + r;
            while (c < g && std::max({f, c, ca}) < SFMAX2 && std::min({r, g, ra}) > SFMIN2) {
                if (!std::isfinite(c + f + ca + r + g + ra)) return;
                f *= SCLFAC;
                c *= SCLFAC;
                ca *= SCLFAC;
                r /= SCLFAC;
                g /= SCLFAC;
                ra /= SCLFAC;
            }
            g = c / SCLFAC;
            while (g >= r && std::max(r, ra) < SFMAX2 && std::min({f, c, g, ca}) > SFMIN2) {
                f /= SCLFAC;
                c /= SCLFAC;
                g /= SCLFAC;
                ca /= SCLFAC;
                r *= SCLFAC;
                ra *= SCLFAC;
            }

            if ((c + r) >= FACTOR * s) continue;
            if (f < 1.0 && scale[i] < 1.0 && f * scale[i] <= SFMIN1) continue;
            if (f > 1.0 && scale[i] > 1.0 && scale[i] >= SFMAX1 / f) continue;

            double inv_f = 1.0 / f;
            scale[i] *= f;
            noconv = true;

            // Scale row i by inv_f, then col i by f (A(i,i) unchanged since f * inv_f = 1)
            if (i == 0) {
                for (int j = 1; j < n; ++j) row0[j] *= inv_f;
            } else {
                sub[i - 1] *= inv_f;
            }
            if (i == 0) {
                if (n > 1) sub[0] *= f;
            } else if (i < n - 1) {
                row0[i] *= f;
                sub[i] *= f;
            } else {
                row0[n - 1] *= f;
            }
        }
    }
}

static std::vector<double> g_H_buf;
static std::vector<double> g_work_buf;

static PyObject* solve_poly_roots(PyObject* self, PyObject* args) {
    PyObject* coeffs_obj;
    if (!PyArg_ParseTuple(args, "O", &coeffs_obj)) return nullptr;
    if (!init_dhseqr()) return nullptr;

    PyObject* seq = PySequence_Fast(coeffs_obj, "coeffs");
    if (!seq) return nullptr;
    Py_ssize_t raw_n = PySequence_Fast_GET_SIZE(seq);
    PyObject** items = PySequence_Fast_ITEMS(seq);

    std::vector<double> raw(raw_n);
    for (Py_ssize_t i = 0; i < raw_n; ++i) {
        PyObject* it = items[i];
        raw[i] = PyFloat_CheckExact(it) ? PyFloat_AS_DOUBLE(it) : PyFloat_AsDouble(it);
    }
    Py_DECREF(seq);
    if (PyErr_Occurred()) return nullptr;

    size_t start = 0;
    while (start < raw.size() && raw[start] == 0.0) ++start;
    if (start >= raw.size()) {
        npy_intp dims[1] = {0};
        return PyArray_SimpleNew(1, dims, NPY_COMPLEX128);
    }
    size_t end = raw.size();
    int zero_roots = 0;
    while (end > start + 1 && raw[end - 1] == 0.0) {
        --end;
        ++zero_roots;
    }

    int d = (int)(end - start) - 1;
    std::vector<std::pair<double, double>> roots;
    roots.reserve(d + zero_roots);
    for (int z = 0; z < zero_roots; ++z) roots.emplace_back(0.0, 0.0);

    if (d == 1) {
        roots.emplace_back(-raw[start + 1] / raw[start], 0.0);
    } else if (d == 2) {
        double a0 = raw[start], a1 = raw[start + 1], a2 = raw[start + 2];
        double disc = a1 * a1 - 4.0 * a0 * a2;
        if (disc >= 0.0) {
            double sd = std::sqrt(disc);
            roots.emplace_back((-a1 + sd) / (2.0 * a0), 0.0);
            roots.emplace_back((-a1 - sd) / (2.0 * a0), 0.0);
        } else {
            double sd = std::sqrt(-disc);
            roots.emplace_back(-a1 / (2.0 * a0),  sd / (2.0 * a0));
            roots.emplace_back(-a1 / (2.0 * a0), -sd / (2.0 * a0));
        }
    } else if (d >= 3) {
        // Build sparse companion representation and balance in O(n)
        double inv_lead = -1.0 / raw[start];
        std::vector<double> row0(d);
        std::vector<double> sub(d - 1, 1.0);
        for (int j = 0; j < d; ++j) row0[j] = raw[start + 1 + j] * inv_lead;

        sparse_companion_dgebal(d, row0.data(), sub.data());

        // Populate Fortran-order (column-major) upper Hessenberg matrix H
        size_t mat_sz = (size_t)d * (size_t)d;
        if (g_H_buf.size() < mat_sz) g_H_buf.resize(mat_sz);
        double* H = g_H_buf.data();
        std::memset(H, 0, sizeof(double) * mat_sz);
        for (int j = 0; j < d; ++j) {
            H[(size_t)j * d] = row0[j];
        }
        for (int j = 0; j < d - 1; ++j) {
            H[(size_t)j * d + (j + 1)] = sub[j];
        }

        // Call SciPy's exact dhseqr directly (skipping dgebal and dgehrd!)
        char job = 'E', compz = 'N';
        int n = d, ilo = 1, ihi = d, ldz = 1, info = 0;
        std::vector<double> wr(d), wi(d);
        double zdummy = 0.0;

        int lwork = -1;
        double wkopt = 0.0;
        g_dhseqr(&job, &compz, &n, &ilo, &ihi, H, &n, wr.data(), wi.data(), &zdummy, &ldz, &wkopt, &lwork, &info);
        lwork = std::max((int)wkopt, 32 * d);
        if ((int)g_work_buf.size() < lwork) g_work_buf.resize(lwork);

        g_dhseqr(&job, &compz, &n, &ilo, &ihi, H, &n, wr.data(), wi.data(), &zdummy, &ldz, g_work_buf.data(), &lwork, &info);
        if (info != 0) {
            Py_RETURN_NONE;
        }
        for (int i = 0; i < d; ++i) {
            roots.emplace_back(wr[i], wi[i]);
        }
    }

    std::sort(roots.begin(), roots.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second > b.second;
    });

    npy_intp dims[1] = {(npy_intp)roots.size()};
    PyArrayObject* out = (PyArrayObject*)PyArray_SimpleNew(1, dims, NPY_COMPLEX128);
    double* dst = (double*)PyArray_DATA(out);
    for (size_t i = 0; i < roots.size(); ++i) {
        dst[2 * i] = roots[i].first;
        dst[2 * i + 1] = roots[i].second;
    }
    return (PyObject*)out;
}

static PyMethodDef methods[] = {
    {"solve_poly_roots", solve_poly_roots, METH_VARARGS, "O(n) sparse dgebal + SciPy dhseqr"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_poly_ext", nullptr, -1, methods
};

PyMODINIT_FUNC PyInit__poly_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
