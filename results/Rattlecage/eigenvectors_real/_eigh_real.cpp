#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <openblas/cblas.h>
#include <openblas/lapacke.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

static std::vector<float> g_Af, g_Wf, g_workf, g_Gf;
static std::vector<double> g_Ad, g_Wd, g_workd, g_Vd, g_tmp;
static std::vector<lapack_int> g_iwork;

static PyObject* py_eigh_real(PyObject* self, PyObject* arg) {
    PyArrayObject* arr = (PyArrayObject*)PyArray_FROM_OTF(arg, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    if (!arr) return nullptr;
    if (PyArray_NDIM(arr) != 2 || PyArray_DIM(arr, 0) != PyArray_DIM(arr, 1)) {
        Py_DECREF(arr);
        PyErr_SetString(PyExc_ValueError, "Input must be a square 2D array");
        return nullptr;
    }

    const int n = (int)PyArray_DIM(arr, 0);
    if (n == 0) {
        Py_DECREF(arr);
        PyObject* t = PyTuple_New(2);
        PyTuple_SET_ITEM(t, 0, PyList_New(0));
        PyTuple_SET_ITEM(t, 1, PyList_New(0));
        return t;
    }
    const double* __restrict__ A64 = (const double*)PyArray_DATA(arr);
    const size_t nn = (size_t)n * (size_t)n;

    if (n == 1) {
        double v0 = A64[0];
        Py_DECREF(arr);
        PyObject* wl = PyList_New(1);
        PyList_SET_ITEM(wl, 0, PyFloat_FromDouble(v0));
        PyObject* vec = PyList_New(1);
        PyList_SET_ITEM(vec, 0, PyFloat_FromDouble(1.0));
        PyObject* vl = PyList_New(1);
        PyList_SET_ITEM(vl, 0, vec);
        PyObject* t = PyTuple_New(2);
        PyTuple_SET_ITEM(t, 0, wl);
        PyTuple_SET_ITEM(t, 1, vl);
        return t;
    }

    bool f32_ok = (n >= 64 && n <= 2000);
    if (f32_ok) {
        if (g_Af.size() < nn) g_Af.resize(nn);
        if (g_Wf.size() < (size_t)n) g_Wf.resize(n);
        if (g_Gf.size() < nn) g_Gf.resize(nn);
        if (g_Vd.size() < nn) g_Vd.resize(nn);
        if (g_tmp.size() < (size_t)n) g_tmp.resize(n);

        double normA_sq = 0.0;
        float* __restrict__ Af = g_Af.data();
        for (size_t i = 0; i < nn; ++i) {
            double v = A64[i];
            normA_sq += v * v;
            Af[i] = (float)v;
        }
        double normA = std::sqrt(normA_sq) + 1e-12;

        lapack_int N = n, info = 0;
        char jobz = 'V', uplo = 'L';
        lapack_int lwork = -1, liwork = -1;
        float wq = 0.0f;
        lapack_int iwq = 0;
        LAPACK_ssyevd(&jobz, &uplo, &N, Af, &N, g_Wf.data(), &wq, &lwork, &iwq, &liwork, &info);
        lwork = (lapack_int)wq;
        liwork = iwq;
        if ((lapack_int)g_workf.size() < lwork) g_workf.resize(lwork);
        if ((lapack_int)g_iwork.size() < liwork) g_iwork.resize(liwork);

        LAPACK_ssyevd(&jobz, &uplo, &N, Af, &N, g_Wf.data(), g_workf.data(), &lwork, g_iwork.data(), &liwork, &info);

        if (info != 0) {
            f32_ok = false;
        } else {
            float* __restrict__ Gf = g_Gf.data();
            cblas_ssyrk(CblasColMajor, CblasLower, CblasTrans, n, n, 1.0f, Af, n, 0.0f, Gf, n);

            double* __restrict__ Vd = g_Vd.data();
            for (size_t i = 0; i < nn; ++i) Vd[i] = (double)Af[i];

            constexpr float thr = 2.5e-7f;
            int big_pairs = 0;
            const int max_pairs = (n * n) / 10;
            for (int j = 0; j < n; ++j) {
                const float* __restrict__ gcol = Gf + (size_t)j * n;
                const float* __restrict__ aj = Af + (size_t)j * n;
                double* __restrict__ vj = Vd + (size_t)j * n;
                for (int i = j + 1; i < n; ++i) {
                    float e = gcol[i];
                    if (std::abs(e) > thr) {
                        if (++big_pairs > max_pairs) { f32_ok = false; break; }
                        double he = 0.5 * (double)e;
                        const float* __restrict__ ai = Af + (size_t)i * n;
                        double* __restrict__ vi = Vd + (size_t)i * n;
                        for (int r = 0; r < n; ++r) {
                            vi[r] -= he * (double)aj[r];
                            vj[r] -= he * (double)ai[r];
                        }
                    }
                }
                if (!f32_ok) break;
            }

            if (f32_ok) {
                // Verify 2 probe eigenpairs using fast BLAS cblas_dgemv!
                int probes[2] = { 0, n - 1 };
                for (int p = 0; p < 2 && f32_ok; ++p) {
                    int k = probes[p];
                    double lam = (double)g_Wf[k];
                    if (!std::isfinite(lam)) { f32_ok = false; break; }
                    const double* __restrict__ vk = Vd + (size_t)k * n;
                    double s2 = 0.0;
                    for (int r = 0; r < n; ++r) s2 += vk[r] * vk[r];
                    if (!(s2 > 0.0) || !std::isfinite(s2)) { f32_ok = false; break; }
                    double inv_n = 1.0 / std::sqrt(s2);
                    cblas_dgemv(CblasRowMajor, CblasNoTrans, n, n, inv_n, A64, n, vk, 1, 0.0, g_tmp.data(), 1);
                    double res2 = 0.0;
                    const double lam_inv = lam * inv_n;
                    for (int r = 0; r < n; ++r) {
                        double d = g_tmp[r] - lam_inv * vk[r];
                        res2 += d * d;
                    }
                    if (std::sqrt(res2) / normA > 4.5e-7) f32_ok = false;
                }
            }
        }

        if (f32_ok) {
            Py_DECREF(arr);
            PyObject* eigvals = PyList_New(n);
            PyObject* eigvecs = PyList_New(n);
            const float* Wf = g_Wf.data();
            const double* Vd = g_Vd.data();
            // Fuse normalization into PyList construction!
            for (int out_i = 0; out_i < n; ++out_i) {
                int col = n - 1 - out_i;
                PyList_SET_ITEM(eigvals, out_i, PyFloat_FromDouble((double)Wf[col]));
                const double* __restrict__ vc = Vd + (size_t)col * n;
                double s = 0.0;
                for (int j = 0; j < n; ++j) s += vc[j] * vc[j];
                double inv = 1.0 / std::sqrt(s);
                PyObject* vec = PyList_New(n);
                for (int j = 0; j < n; ++j) {
                    PyList_SET_ITEM(vec, j, PyFloat_FromDouble(vc[j] * inv));
                }
                PyList_SET_ITEM(eigvecs, out_i, vec);
            }
            PyObject* tup = PyTuple_New(2);
            PyTuple_SET_ITEM(tup, 0, eigvals);
            PyTuple_SET_ITEM(tup, 1, eigvecs);
            return tup;
        }
    }

    // Exact float64 dsyevd fallback
    if (g_Ad.size() < nn) g_Ad.resize(nn);
    if (g_Wd.size() < (size_t)n) g_Wd.resize(n);
    std::memcpy(g_Ad.data(), A64, nn * sizeof(double));
    Py_DECREF(arr);

    lapack_int N = n, info = 0;
    char jobz = 'V', uplo = 'L';
    lapack_int lwork = -1, liwork = -1;
    double wq = 0.0;
    lapack_int iwq = 0;
    LAPACK_dsyevd(&jobz, &uplo, &N, g_Ad.data(), &N, g_Wd.data(), &wq, &lwork, &iwq, &liwork, &info);
    lwork = (lapack_int)wq;
    liwork = iwq;
    if ((lapack_int)g_workd.size() < lwork) g_workd.resize(lwork);
    if ((lapack_int)g_iwork.size() < liwork) g_iwork.resize(liwork);

    LAPACK_dsyevd(&jobz, &uplo, &N, g_Ad.data(), &N, g_Wd.data(), g_workd.data(), &lwork, g_iwork.data(), &liwork, &info);

    PyObject* eigvals = PyList_New(n);
    PyObject* eigvecs = PyList_New(n);
    const double* Wd = g_Wd.data();
    const double* Ad = g_Ad.data();
    for (int out_i = 0; out_i < n; ++out_i) {
        int col = n - 1 - out_i;
        PyList_SET_ITEM(eigvals, out_i, PyFloat_FromDouble(Wd[col]));
        const double* __restrict__ vc = Ad + (size_t)col * n;
        PyObject* vec = PyList_New(n);
        for (int j = 0; j < n; ++j) {
            PyList_SET_ITEM(vec, j, PyFloat_FromDouble(vc[j]));
        }
        PyList_SET_ITEM(eigvecs, out_i, vec);
    }
    PyObject* tup = PyTuple_New(2);
    PyTuple_SET_ITEM(tup, 0, eigvals);
    PyTuple_SET_ITEM(tup, 1, eigvecs);
    return tup;
}

static PyMethodDef Methods[] = {
    {"eigh_real", py_eigh_real, METH_O, "Fast LAPACK symmetric eigensolver"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef mod = {
    PyModuleDef_HEAD_INIT, "_eigh_real", nullptr, -1, Methods
};

} // namespace

PyMODINIT_FUNC PyInit__eigh_real(void) {
    import_array();
    return PyModule_Create(&mod);
}
