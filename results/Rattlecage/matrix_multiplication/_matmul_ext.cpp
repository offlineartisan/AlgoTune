#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <dlfcn.h>
#include <cblas.h>
#include <immintrin.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>

typedef void (*cblas_dgemm64_fn)(int, int, int, int64_t, int64_t, int64_t, double, const double*, int64_t, const double*, int64_t, double, double*, int64_t);
static cblas_dgemm64_fn g_dgemm64 = nullptr;
static bool g_inited = false;

static void init_dgemm64() {
    if (g_inited) return;
    g_inited = true;
    void* h = dlopen(nullptr, RTLD_LAZY);
    if (h) g_dgemm64 = reinterpret_cast<cblas_dgemm64_fn>(dlsym(h, "cblas_dgemm64_"));
    if (!g_dgemm64) {
        FILE* f = fopen("/proc/self/maps", "r");
        if (f) {
            char line[1024];
            while (fgets(line, sizeof(line), f)) {
                if (strstr(line, "libopenblas64_p")) {
                    char* slash = strchr(line, '/');
                    if (slash) {
                        char* nl = strchr(slash, '\n');
                        if (nl) *nl = '\0';
                        void* nh = dlopen(slash, RTLD_LAZY | RTLD_NOLOAD);
                        if (nh) g_dgemm64 = reinterpret_cast<cblas_dgemm64_fn>(dlsym(nh, "cblas_dgemm64_"));
                    }
                    break;
                }
            }
            fclose(f);
        }
    }
}

static double* g_bufA = nullptr;
static size_t  g_capA = 0;
static double* g_bufB = nullptr;
static size_t  g_capB = 0;

static inline double* ensure_buf(double*& buf, size_t& cap, size_t need) {
    if (need > cap) {
        if (buf) free(buf);
        size_t alloc_bytes = ((need * sizeof(double) + 63) / 64) * 64;
        if (alloc_bytes < 64) alloc_bytes = 64;
        if (posix_memalign((void**)&buf, 64, alloc_bytes) != 0) {
            buf = nullptr;
            cap = 0;
            return nullptr;
        }
        cap = need;
    }
    return buf;
}

static inline bool unpack_matrix(PyObject* obj, double*& out_ptr, int& rows, int& cols,
                                 double*& scratch, size_t& scratch_cap, PyArrayObject*& ref_arr) {
    ref_arr = nullptr;
    if (PyArray_Check(obj)) {
        PyArrayObject* arr = (PyArrayObject*)PyArray_FROM_OTF(obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
        if (!arr) return false;
        rows = (int)PyArray_DIM(arr, 0);
        cols = (int)PyArray_DIM(arr, 1);
        out_ptr = (double*)PyArray_DATA(arr);
        ref_arr = arr;
        return true;
    }
    if (PyList_CheckExact(obj)) {
        rows = (int)PyList_GET_SIZE(obj);
        if (rows == 0) { cols = 0; out_ptr = nullptr; return true; }
        PyObject* r0 = PyList_GET_ITEM(obj, 0);
        if (PyList_CheckExact(r0)) {
            cols = (int)PyList_GET_SIZE(r0);
            size_t total = (size_t)rows * (size_t)cols;
            double* dst = ensure_buf(scratch, scratch_cap, total);
            if (!dst) { PyErr_NoMemory(); return false; }
            for (int r = 0; r < rows; ++r) {
                PyObject* row = PyList_GET_ITEM(obj, r);
                PyObject** items = ((PyListObject*)row)->ob_item;
                double* __restrict drow = dst + (size_t)r * cols;
                int c = 0;
                for (; c + 4 <= cols; c += 4) {
                    if (c + 16 < cols) {
                        _mm_prefetch((const char*)items[c + 12], _MM_HINT_T0);
                        _mm_prefetch((const char*)items[c + 13], _MM_HINT_T0);
                        _mm_prefetch((const char*)items[c + 14], _MM_HINT_T0);
                        _mm_prefetch((const char*)items[c + 15], _MM_HINT_T0);
                    }
                    PyObject* o0 = items[c];
                    PyObject* o1 = items[c + 1];
                    PyObject* o2 = items[c + 2];
                    PyObject* o3 = items[c + 3];
                    if (__builtin_expect(PyFloat_CheckExact(o0) && PyFloat_CheckExact(o1) &&
                                         PyFloat_CheckExact(o2) && PyFloat_CheckExact(o3), 1)) {
                        drow[c]     = PyFloat_AS_DOUBLE(o0);
                        drow[c + 1] = PyFloat_AS_DOUBLE(o1);
                        drow[c + 2] = PyFloat_AS_DOUBLE(o2);
                        drow[c + 3] = PyFloat_AS_DOUBLE(o3);
                    } else {
                        drow[c]     = PyFloat_AsDouble(o0);
                        drow[c + 1] = PyFloat_AsDouble(o1);
                        drow[c + 2] = PyFloat_AsDouble(o2);
                        drow[c + 3] = PyFloat_AsDouble(o3);
                    }
                }
                for (; c < cols; ++c) {
                    PyObject* o = items[c];
                    drow[c] = PyFloat_CheckExact(o) ? PyFloat_AS_DOUBLE(o) : PyFloat_AsDouble(o);
                }
            }
            if (PyErr_Occurred()) return false;
            out_ptr = dst;
            return true;
        }
    }
    PyArrayObject* arr = (PyArrayObject*)PyArray_FROM_OTF(obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    if (!arr) return false;
    rows = (int)PyArray_DIM(arr, 0);
    cols = (int)PyArray_DIM(arr, 1);
    out_ptr = (double*)PyArray_DATA(arr);
    ref_arr = arr;
    return true;
}

static PyObject* matmul(PyObject* self, PyObject* args) {
    PyObject *A_obj, *B_obj;
    if (!PyArg_ParseTuple(args, "OO", &A_obj, &B_obj)) return nullptr;
    init_dgemm64();

    double *A = nullptr, *B = nullptr;
    int n = 0, m1 = 0, m2 = 0, p = 0;
    PyArrayObject *refA = nullptr, *refB = nullptr;

    if (!unpack_matrix(A_obj, A, n, m1, g_bufA, g_capA, refA)) return nullptr;
    if (!unpack_matrix(B_obj, B, m2, p, g_bufB, g_capB, refB)) {
        Py_XDECREF(refA);
        return nullptr;
    }

    npy_intp dims[2] = {n, p};
    PyArrayObject* C_arr = (PyArrayObject*)PyArray_SimpleNew(2, dims, NPY_DOUBLE);
    if (!C_arr) {
        Py_XDECREF(refA);
        Py_XDECREF(refB);
        return nullptr;
    }
    double* C = (double*)PyArray_DATA(C_arr);

    if (n > 0 && p > 0) {
        if (m1 == 0) {
            std::memset(C, 0, sizeof(double) * (size_t)n * p);
        } else if (g_dgemm64) {
            g_dgemm64(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                      n, p, m1, 1.0, A, m1, B, p, 0.0, C, p);
        } else {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        n, p, m1, 1.0, A, m1, B, p, 0.0, C, p);
        }
    }

    Py_XDECREF(refA);
    Py_XDECREF(refB);
    return (PyObject*)C_arr;
}

static PyMethodDef methods[] = {
    {"matmul", matmul, METH_VARARGS, "Prefetched C-API unpack + OpenBLAS64 dgemm"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_matmul_ext", nullptr, -1, methods
};

PyMODINIT_FUNC PyInit__matmul_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
