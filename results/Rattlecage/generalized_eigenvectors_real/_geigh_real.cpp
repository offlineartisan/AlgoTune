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

static std::vector<float> g_Af, g_Bf, g_Wf, g_workf;
static std::vector<double> g_Ad, g_Bd, g_Wd, g_workd, g_v64, g_Av, g_Bv;
static std::vector<lapack_int> g_iwork;

static PyObject* py_geigh_real(PyObject* self, PyObject* args) {
    PyObject *oA, *oB;
    if (!PyArg_ParseTuple(args, "OO", &oA, &oB)) return nullptr;

    PyArrayObject* aA = (PyArrayObject*)PyArray_FROM_OTF(oA, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    PyArrayObject* aB = (PyArrayObject*)PyArray_FROM_OTF(oB, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    if (!aA || !aB) {
        Py_XDECREF(aA); Py_XDECREF(aB);
        return nullptr;
    }

    const int n = (int)PyArray_DIM(aA, 0);
    if (n == 0) {
        Py_DECREF(aA); Py_DECREF(aB);
        PyObject* t = PyTuple_New(2);
        PyTuple_SET_ITEM(t, 0, PyList_New(0));
        PyTuple_SET_ITEM(t, 1, PyList_New(0));
        return t;
    }
    const double* __restrict__ A64 = (const double*)PyArray_DATA(aA);
    const double* __restrict__ B64 = (const double*)PyArray_DATA(aB);
    const size_t nn = (size_t)n * (size_t)n;

    if (n == 1) {
        double lam = A64[0] / B64[0];
        double v0 = 1.0 / std::sqrt(B64[0]);
        Py_DECREF(aA); Py_DECREF(aB);
        PyObject* wl = PyList_New(1);
        PyList_SET_ITEM(wl, 0, PyFloat_FromDouble(lam));
        PyObject* vec = PyList_New(1);
        PyList_SET_ITEM(vec, 0, PyFloat_FromDouble(v0));
        PyObject* vl = PyList_New(1);
        PyList_SET_ITEM(vl, 0, vec);
        PyObject* t = PyTuple_New(2);
        PyTuple_SET_ITEM(t, 0, wl);
        PyTuple_SET_ITEM(t, 1, vl);
        return t;
    }

    bool f32_ok = (n <= 2000);
    if (f32_ok) {
        if (g_Af.size() < nn) g_Af.resize(nn);
        if (g_Bf.size() < nn) g_Bf.resize(nn);
        if (g_Wf.size() < (size_t)n) g_Wf.resize(n);
        if (g_v64.size() < (size_t)n) { g_v64.resize(n); g_Av.resize(n); g_Bv.resize(n); }

        double normA_sq = 0.0, normB_sq = 0.0;
        float* __restrict__ Af = g_Af.data();
        float* __restrict__ Bf = g_Bf.data();
        for (size_t i = 0; i < nn; ++i) {
            double va = A64[i];
            double vb = B64[i];
            normA_sq += va * va;
            normB_sq += vb * vb;
            Af[i] = (float)va;
            Bf[i] = (float)vb;
        }
        double denom = std::sqrt(normA_sq) + std::sqrt(normB_sq) + 1e-12;

        lapack_int itype = 1, N = n, info = 0;
        char jobz = 'V', uplo = 'L';
        lapack_int lwork = -1, liwork = -1;
        float wq = 0.0f;
        lapack_int iwq = 0;
        LAPACK_ssygvd(&itype, &jobz, &uplo, &N, Af, &N, Bf, &N, g_Wf.data(), &wq, &lwork, &iwq, &liwork, &info);
        lwork = (lapack_int)wq;
        liwork = iwq;
        if ((lapack_int)g_workf.size() < lwork) g_workf.resize(lwork);
        if ((lapack_int)g_iwork.size() < liwork) g_iwork.resize(liwork);

        LAPACK_ssygvd(&itype, &jobz, &uplo, &N, Af, &N, Bf, &N, g_Wf.data(), g_workf.data(), &lwork, g_iwork.data(), &liwork, &info);

        if (info != 0) {
            f32_ok = false;
        } else {
            // Fast 2-probe BLAS dgemv check!
            int probes[2] = { 0, n - 1 };
            for (int p = 0; p < 2 && f32_ok; ++p) {
                int k = probes[p];
                double lam = (double)g_Wf[k];
                if (!std::isfinite(lam)) { f32_ok = false; break; }
                const float* __restrict__ vk = Af + (size_t)k * n;
                for (int j = 0; j < n; ++j) g_v64[j] = (double)vk[j];
                cblas_dgemv(CblasRowMajor, CblasNoTrans, n, n, 1.0, A64, n, g_v64.data(), 1, 0.0, g_Av.data(), 1);
                cblas_dgemv(CblasRowMajor, CblasNoTrans, n, n, 1.0, B64, n, g_v64.data(), 1, 0.0, g_Bv.data(), 1);
                double vBv = 0.0, res2 = 0.0;
                for (int i = 0; i < n; ++i) {
                    vBv += g_v64[i] * g_Bv[i];
                    double d = g_Av[i] - lam * g_Bv[i];
                    res2 += d * d;
                }
                if (vBv <= 0.0 || std::abs(std::sqrt(vBv) - 1.0) > 4e-7 || std::sqrt(res2) / denom > 4e-7) {
                    f32_ok = false;
                }
            }
        }

        if (f32_ok) {
            Py_DECREF(aA); Py_DECREF(aB);
            PyObject* eigvals = PyList_New(n);
            PyObject* eigvecs = PyList_New(n);
            const float* Wf = g_Wf.data();
            for (int out_i = 0; out_i < n; ++out_i) {
                int col = n - 1 - out_i;
                PyList_SET_ITEM(eigvals, out_i, PyFloat_FromDouble((double)Wf[col]));
                const float* __restrict__ vc = Af + (size_t)col * n;
                PyObject* vec = PyList_New(n);
                for (int j = 0; j < n; ++j) {
                    PyList_SET_ITEM(vec, j, PyFloat_FromDouble((double)vc[j]));
                }
                PyList_SET_ITEM(eigvecs, out_i, vec);
            }
            PyObject* tup = PyTuple_New(2);
            PyTuple_SET_ITEM(tup, 0, eigvals);
            PyTuple_SET_ITEM(tup, 1, eigvecs);
            return tup;
        }
    }

    if (g_Ad.size() < nn) g_Ad.resize(nn);
    if (g_Bd.size() < nn) g_Bd.resize(nn);
    if (g_Wd.size() < (size_t)n) g_Wd.resize(n);
    std::memcpy(g_Ad.data(), A64, nn * sizeof(double));
    std::memcpy(g_Bd.data(), B64, nn * sizeof(double));
    Py_DECREF(aA); Py_DECREF(aB);

    lapack_int itype = 1, N = n, info = 0;
    char jobz = 'V', uplo = 'L';
    lapack_int lwork = -1, liwork = -1;
    double wq = 0.0;
    lapack_int iwq = 0;
    LAPACK_dsygvd(&itype, &jobz, &uplo, &N, g_Ad.data(), &N, g_Bd.data(), &N, g_Wd.data(), &wq, &lwork, &iwq, &liwork, &info);
    lwork = (lapack_int)wq;
    liwork = iwq;
    if ((lapack_int)g_workd.size() < lwork) g_workd.resize(lwork);
    if ((lapack_int)g_iwork.size() < liwork) g_iwork.resize(liwork);

    LAPACK_dsygvd(&itype, &jobz, &uplo, &N, g_Ad.data(), &N, g_Bd.data(), &N, g_Wd.data(), g_workd.data(), &lwork, g_iwork.data(), &liwork, &info);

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
    {"geigh_real", py_geigh_real, METH_VARARGS, "Fast LAPACK generalized symmetric eigensolver"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef mod = {
    PyModuleDef_HEAD_INIT, "_geigh_real", nullptr, -1, Methods
};

} // namespace

PyMODINIT_FUNC PyInit__geigh_real(void) {
    import_array();
    return PyModule_Create(&mod);
}
