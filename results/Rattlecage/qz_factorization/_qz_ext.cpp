#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <vector>
#include <cstring>

extern "C" {
void dgges3_(
    const char* jobvsl, const char* jobvsr, const char* sort,
    void* selctg, const int* n,
    double* a, const int* lda, double* b, const int* ldb,
    int* sdim, double* alphar, double* alphai, double* beta,
    double* vsl, const int* ldvsl, double* vsr, const int* ldvsr,
    double* work, const int* lwork, int* bwork, int* info
);
}

static std::vector<double> g_work;
static std::vector<double> g_alphar;
static std::vector<double> g_alphai;
static std::vector<double> g_beta;

static bool unpack_fortran(PyObject* obj, double* dst, int n) {
    if (PyList_CheckExact(obj)) {
        for (int r = 0; r < n; ++r) {
            PyObject* row = PyList_GET_ITEM(obj, r);
            if (PyList_CheckExact(row)) {
                PyObject** items = ((PyListObject*)row)->ob_item;
                for (int c = 0; c < n; ++c) {
                    PyObject* o = items[c];
                    dst[(size_t)c * n + r] = PyFloat_CheckExact(o) ? PyFloat_AS_DOUBLE(o) : PyFloat_AsDouble(o);
                }
            } else {
                PyObject* seq = PySequence_Fast(row, "row");
                if (!seq) return false;
                PyObject** items = PySequence_Fast_ITEMS(seq);
                for (int c = 0; c < n; ++c) {
                    PyObject* o = items[c];
                    dst[(size_t)c * n + r] = PyFloat_CheckExact(o) ? PyFloat_AS_DOUBLE(o) : PyFloat_AsDouble(o);
                }
                Py_DECREF(seq);
            }
        }
        return !PyErr_Occurred();
    }
    PyArrayObject* arr = (PyArrayObject*)PyArray_FROM_OTF(obj, NPY_DOUBLE, NPY_ARRAY_F_CONTIGUOUS);
    if (!arr) return false;
    std::memcpy(dst, PyArray_DATA(arr), sizeof(double) * (size_t)n * n);
    Py_DECREF(arr);
    return true;
}

static PyObject* solve_qz(PyObject* self, PyObject* args) {
    PyObject *A_obj, *B_obj;
    if (!PyArg_ParseTuple(args, "OO", &A_obj, &B_obj)) return nullptr;

    int n = 0;
    if (PyList_CheckExact(A_obj)) {
        n = (int)PyList_GET_SIZE(A_obj);
    } else if (PyArray_Check(A_obj)) {
        n = (int)PyArray_DIM((PyArrayObject*)A_obj, 0);
    } else {
        n = (int)PySequence_Size(A_obj);
    }
    if (n <= 0) Py_RETURN_NONE;

    npy_intp dims[2] = {n, n};
    // Allocate Fortran-contiguous output arrays directly!
    PyArrayObject* AA_arr = (PyArrayObject*)PyArray_EMPTY(2, dims, NPY_DOUBLE, 1);
    PyArrayObject* BB_arr = (PyArrayObject*)PyArray_EMPTY(2, dims, NPY_DOUBLE, 1);
    PyArrayObject* Q_arr  = (PyArrayObject*)PyArray_EMPTY(2, dims, NPY_DOUBLE, 1);
    PyArrayObject* Z_arr  = (PyArrayObject*)PyArray_EMPTY(2, dims, NPY_DOUBLE, 1);
    if (!AA_arr || !BB_arr || !Q_arr || !Z_arr) {
        Py_XDECREF(AA_arr); Py_XDECREF(BB_arr); Py_XDECREF(Q_arr); Py_XDECREF(Z_arr);
        return nullptr;
    }

    double* AA = (double*)PyArray_DATA(AA_arr);
    double* BB = (double*)PyArray_DATA(BB_arr);
    double* Q  = (double*)PyArray_DATA(Q_arr);
    double* Z  = (double*)PyArray_DATA(Z_arr);

    if (!unpack_fortran(A_obj, AA, n) || !unpack_fortran(B_obj, BB, n)) {
        Py_DECREF(AA_arr); Py_DECREF(BB_arr); Py_DECREF(Q_arr); Py_DECREF(Z_arr);
        return nullptr;
    }

    if ((int)g_alphar.size() < n) {
        g_alphar.resize(n);
        g_alphai.resize(n);
        g_beta.resize(n);
    }

    char jobvsl = 'V', jobvsr = 'V', sort = 'N';
    int sdim = 0, info = 0;
    int lwork = -1;
    double wkopt = 0.0;
    dgges3_(&jobvsl, &jobvsr, &sort, nullptr, &n,
            AA, &n, BB, &n, &sdim,
            g_alphar.data(), g_alphai.data(), g_beta.data(),
            Q, &n, Z, &n,
            &wkopt, &lwork, nullptr, &info);
    lwork = (int)wkopt + 1;
    if ((int)g_work.size() < lwork) g_work.resize(lwork);

    dgges3_(&jobvsl, &jobvsr, &sort, nullptr, &n,
            AA, &n, BB, &n, &sdim,
            g_alphar.data(), g_alphai.data(), g_beta.data(),
            Q, &n, Z, &n,
            g_work.data(), &lwork, nullptr, &info);

    if (info != 0) {
        Py_DECREF(AA_arr); Py_DECREF(BB_arr); Py_DECREF(Q_arr); Py_DECREF(Z_arr);
        Py_RETURN_NONE;
    }

    PyObject* qz_dict = PyDict_New();
    PyDict_SetItemString(qz_dict, "AA", (PyObject*)AA_arr);
    PyDict_SetItemString(qz_dict, "BB", (PyObject*)BB_arr);
    PyDict_SetItemString(qz_dict, "Q",  (PyObject*)Q_arr);
    PyDict_SetItemString(qz_dict, "Z",  (PyObject*)Z_arr);
    Py_DECREF(AA_arr); Py_DECREF(BB_arr); Py_DECREF(Q_arr); Py_DECREF(Z_arr);

    PyObject* res = PyDict_New();
    PyDict_SetItemString(res, "QZ", qz_dict);
    Py_DECREF(qz_dict);
    return res;
}

static PyMethodDef methods[] = {
    {"solve_qz", solve_qz, METH_VARARGS, "Fast blocked multi-shift QZ via LAPACK dgges3"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_qz_ext", nullptr, -1, methods
};

PyMODINIT_FUNC PyInit__qz_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
