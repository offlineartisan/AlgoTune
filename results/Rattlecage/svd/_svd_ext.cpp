#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <dlfcn.h>
#include <cblas.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>

extern "C" {
void dsyevd_(const char* jobz, const char* uplo, const int* n, double* a, const int* lda,
             double* w, double* work, const int* lwork, int* iwork, const int* liwork, int* info);
void dgesdd_(const char* jobz, const int* m, const int* n, double* a, const int* lda,
             double* s, double* u, const int* ldu, double* vt, const int* ldvt,
             double* work, const int* lwork, int* iwork, int* info);
}

// Function pointers into NumPy's faster bundled OpenBLAS64 (Cooperlake Zen4-tuned!)
typedef void (*cblas_dsyrk64_fn)(int, int, int, int64_t, int64_t, double, const double*, int64_t, double, double*, int64_t);
typedef void (*cblas_dgemm64_fn)(int, int, int, int64_t, int64_t, int64_t, double, const double*, int64_t, const double*, int64_t, double, double*, int64_t);
typedef void (*dsyevd64_fn)(const char*, const char*, const int64_t*, double*, const int64_t*, double*, double*, const int64_t*, int64_t*, const int64_t*, int64_t*);
typedef void (*dgesdd64_fn)(const char*, const int64_t*, const int64_t*, double*, const int64_t*, double*, double*, const int64_t*, double*, const int64_t*, double*, const int64_t*, int64_t*, int64_t*);

static cblas_dsyrk64_fn g_dsyrk64 = nullptr;
static cblas_dgemm64_fn g_dgemm64 = nullptr;
static dsyevd64_fn      g_dsyevd64 = nullptr;
static dgesdd64_fn      g_dgesdd64 = nullptr;
static bool             g_blas_inited = false;

static void init_numpy_blas() {
    if (g_blas_inited) return;
    g_blas_inited = true;
    // NumPy's OpenBLAS64 is already loaded in the process via numpy._core/_multiarray_umath
    void* h = dlopen(nullptr, RTLD_LAZY);
    if (h) {
        g_dsyrk64  = reinterpret_cast<cblas_dsyrk64_fn>(dlsym(h, "cblas_dsyrk64_"));
        g_dgemm64  = reinterpret_cast<cblas_dgemm64_fn>(dlsym(h, "cblas_dgemm64_"));
        g_dsyevd64 = reinterpret_cast<dsyevd64_fn>(dlsym(h, "dsyevd_64_"));
        g_dgesdd64 = reinterpret_cast<dgesdd64_fn>(dlsym(h, "dgesdd_64_"));
    }
    if (!g_dsyevd64 || !g_dgemm64 || !g_dsyrk64) {
        // Try finding via numpy module path
        PyObject* np_mod = PyImport_ImportModule("numpy");
        if (np_mod) {
            PyObject* np_file = PyObject_GetAttrString(np_mod, "__file__");
            Py_DECREF(np_mod);
            if (np_file && PyUnicode_Check(np_file)) {
                const char* path = PyUnicode_AsUTF8(np_file);
                // Find libopenblas64_p in /proc/self/maps
                FILE* f = fopen("/proc/self/maps", "r");
                if (f) {
                    char line[1024];
                    while (fgets(line, sizeof(line), f)) {
                        char* p = strstr(line, "libopenblas64_p");
                        if (p) {
                            char* s = line;
                            char* slash = strchr(s, '/');
                            if (slash) {
                                char* nl = strchr(slash, '\n');
                                if (nl) *nl = '\0';
                                void* nh = dlopen(slash, RTLD_LAZY | RTLD_NOLOAD);
                                if (nh) {
                                    g_dsyrk64  = reinterpret_cast<cblas_dsyrk64_fn>(dlsym(nh, "cblas_dsyrk64_"));
                                    g_dgemm64  = reinterpret_cast<cblas_dgemm64_fn>(dlsym(nh, "cblas_dgemm64_"));
                                    g_dsyevd64 = reinterpret_cast<dsyevd64_fn>(dlsym(nh, "dsyevd_64_"));
                                    g_dgesdd64 = reinterpret_cast<dgesdd64_fn>(dlsym(nh, "dgesdd_64_"));
                                }
                            }
                            break;
                        }
                    }
                    fclose(f);
                }
                (void)path;
            }
            Py_XDECREF(np_file);
        }
    }
}

static std::vector<double>  g_scaled;
static std::vector<double>  g_work;
static std::vector<int64_t> g_iwork64;
static std::vector<int>     g_iwork32;

static PyObject* solve_svd(PyObject* self, PyObject* args) {
    PyObject* mat_obj;
    if (!PyArg_ParseTuple(args, "O", &mat_obj)) return nullptr;
    init_numpy_blas();

    PyArrayObject* A_arr = (PyArrayObject*)PyArray_FROM_OTF(mat_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    if (!A_arr) return nullptr;
    if (PyArray_NDIM(A_arr) != 2) {
        Py_DECREF(A_arr);
        Py_RETURN_NONE;
    }

    int rows = (int)PyArray_DIM(A_arr, 0);
    int cols = (int)PyArray_DIM(A_arr, 1);
    int k = std::min(rows, cols);
    if (k == 0) {
        Py_DECREF(A_arr);
        Py_RETURN_NONE;
    }
    const double* A = (const double*)PyArray_DATA(A_arr);

    npy_intp dims_U[2] = {rows, k};
    npy_intp dims_S[1] = {k};
    npy_intp dims_V[2] = {cols, k};

    bool use64 = (g_dsyrk64 && g_dsyevd64 && g_dgemm64);

    if (k >= 8) {
        // Allocate G directly as Fortran-contiguous (k x k) NumPy array!
        // In Fortran order (k x k), column j is eigenvector j -> THAT IS DIRECTLY V (if rows>=cols) or U (if rows<cols) with ZERO TRANSPOSE COPY!!
        npy_intp dims_kk[2] = {k, k};
        PyArrayObject* G_arr = (PyArrayObject*)PyArray_EMPTY(2, dims_kk, NPY_DOUBLE, 1); // Fortran-contiguous!
        PyArrayObject* S_arr = (PyArrayObject*)PyArray_SimpleNew(1, dims_S, NPY_DOUBLE);
        double* G = (double*)PyArray_DATA(G_arr);
        double* S = (double*)PyArray_DATA(S_arr);

        // Compute G = A^T A (if rows >= cols) or A A^T (if rows < cols) into upper triangle of Fortran G
        // Remember: RowMajor Lower == ColMajor Upper!
        if (use64) {
            if (rows >= cols) {
                g_dsyrk64(CblasRowMajor, CblasLower, CblasTrans, k, rows, 1.0, A, cols, 0.0, G, k);
            } else {
                g_dsyrk64(CblasRowMajor, CblasLower, CblasNoTrans, k, cols, 1.0, A, cols, 0.0, G, k);
            }
        } else {
            if (rows >= cols) {
                cblas_dsyrk(CblasRowMajor, CblasLower, CblasTrans, k, rows, 1.0, A, cols, 0.0, G, k);
            } else {
                cblas_dsyrk(CblasRowMajor, CblasLower, CblasNoTrans, k, cols, 1.0, A, cols, 0.0, G, k);
            }
        }

        char jobz = 'V', uplo = 'U';
        int64_t info64 = 0;
        if (use64) {
            int64_t k64 = k, lw = -1, liw = -1, iwkopt = 0;
            double wkopt = 0.0;
            g_dsyevd64(&jobz, &uplo, &k64, G, &k64, S, &wkopt, &lw, &iwkopt, &liw, &info64);
            lw = (int64_t)wkopt + 1;
            liw = iwkopt + 1;
            if ((int64_t)g_work.size() < lw) g_work.resize(lw);
            if ((int64_t)g_iwork64.size() < liw) g_iwork64.resize(liw);
            g_dsyevd64(&jobz, &uplo, &k64, G, &k64, S, g_work.data(), &lw, g_iwork64.data(), &liw, &info64);
        } else {
            int info32 = 0, lw = -1, liw = -1, iwkopt = 0;
            double wkopt = 0.0;
            dsyevd_(&jobz, &uplo, &k, G, &k, S, &wkopt, &lw, &iwkopt, &liw, &info32);
            lw = (int)wkopt + 1;
            liw = iwkopt + 1;
            if ((int)g_work.size() < lw) g_work.resize(lw);
            if ((int)g_iwork32.size() < liw) g_iwork32.resize(liw);
            dsyevd_(&jobz, &uplo, &k, G, &k, S, g_work.data(), &lw, g_iwork32.data(), &liw, &info32);
            info64 = info32;
        }

        if (info64 == 0 && S[k - 1] > 0.0 && S[0] >= 1e-7 * S[k - 1]) {
            // Note: G_arr is Fortran-contiguous (k x k) so in C memory row j = eigenvector j!
            // Build scaled copy Gs (row-major k x k) where row j = G_row[j] / sqrt(S[j]), and set S[j] = sqrt(S[j])!
            size_t kk = (size_t)k * k;
            if (g_scaled.size() < kk) g_scaled.resize(kk);
            double* Gs = g_scaled.data();
            for (int j = 0; j < k; ++j) {
                double sj = std::sqrt(S[j]);
                S[j] = sj;
                double inv_s = 1.0 / sj;
                const double* __restrict src = G + (size_t)j * k;
                double* __restrict dst = Gs + (size_t)j * k;
                for (int c = 0; c < k; ++c) dst[c] = src[c] * inv_s;
            }

            PyArrayObject* U_arr = nullptr;
            PyArrayObject* V_arr = nullptr;
            if (rows >= cols) {
                // V is DIRECTLY G_arr (zero copy!!), U = A * Gs^T
                V_arr = G_arr;
                U_arr = (PyArrayObject*)PyArray_SimpleNew(2, dims_U, NPY_DOUBLE);
                double* U = (double*)PyArray_DATA(U_arr);
                if (use64) {
                    g_dgemm64(CblasRowMajor, CblasNoTrans, CblasTrans,
                              rows, k, k, 1.0, A, k, Gs, k, 0.0, U, k);
                } else {
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                rows, k, k, 1.0, A, k, Gs, k, 0.0, U, k);
                }
            } else {
                // U is DIRECTLY G_arr (zero copy!!), V = A^T * Gs^T
                U_arr = G_arr;
                V_arr = (PyArrayObject*)PyArray_SimpleNew(2, dims_V, NPY_DOUBLE);
                double* V = (double*)PyArray_DATA(V_arr);
                if (use64) {
                    g_dgemm64(CblasRowMajor, CblasTrans, CblasTrans,
                              cols, k, k, 1.0, A, cols, Gs, k, 0.0, V, k);
                } else {
                    cblas_dgemm(CblasRowMajor, CblasTrans, CblasTrans,
                                cols, k, k, 1.0, A, cols, Gs, k, 0.0, V, k);
                }
            }

            Py_DECREF(A_arr);
            PyObject* res = PyDict_New();
            PyDict_SetItemString(res, "U", (PyObject*)U_arr);
            PyDict_SetItemString(res, "S", (PyObject*)S_arr);
            PyDict_SetItemString(res, "V", (PyObject*)V_arr);
            Py_DECREF(U_arr); Py_DECREF(S_arr); Py_DECREF(V_arr);
            return res;
        }
        Py_DECREF(G_arr);
        Py_DECREF(S_arr);
    }

    // Fallback: direct dgesdd
    std::vector<double> A_copy(A, A + (size_t)rows * cols);
    PyArrayObject* U_arr = (PyArrayObject*)PyArray_SimpleNew(2, dims_U, NPY_DOUBLE);
    PyArrayObject* S_arr = (PyArrayObject*)PyArray_SimpleNew(1, dims_S, NPY_DOUBLE);
    PyArrayObject* V_arr = (PyArrayObject*)PyArray_EMPTY(2, dims_V, NPY_DOUBLE, 1); // Fortran cols x k == row-major k x cols!
    double* U = (double*)PyArray_DATA(U_arr);
    double* S = (double*)PyArray_DATA(S_arr);
    double* V = (double*)PyArray_DATA(V_arr);

    char jobz = 'S';
    int fm = cols, fn = rows, info = 0;
    int lwork = -1;
    double wkopt = 0.0;
    int liwork = 8 * k;
    if ((int)g_iwork32.size() < liwork) g_iwork32.resize(liwork);
    dgesdd_(&jobz, &fm, &fn, A_copy.data(), &fm, S, V, &fm, U, &k, &wkopt, &lwork, g_iwork32.data(), &info);
    lwork = (int)wkopt + 1;
    if ((int)g_work.size() < lwork) g_work.resize(lwork);
    dgesdd_(&jobz, &fm, &fn, A_copy.data(), &fm, S, V, &fm, U, &k, g_work.data(), &lwork, g_iwork32.data(), &info);

    Py_DECREF(A_arr);
    if (info != 0) {
        Py_DECREF(U_arr); Py_DECREF(S_arr); Py_DECREF(V_arr);
        Py_RETURN_NONE;
    }

    PyObject* res = PyDict_New();
    PyDict_SetItemString(res, "U", (PyObject*)U_arr);
    PyDict_SetItemString(res, "S", (PyObject*)S_arr);
    PyDict_SetItemString(res, "V", (PyObject*)V_arr);
    Py_DECREF(U_arr); Py_DECREF(S_arr); Py_DECREF(V_arr);
    return res;
}

static PyMethodDef methods[] = {
    {"solve_svd", solve_svd, METH_VARARGS, "Zero-copy Gram-matrix SVD via OpenBLAS64"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_svd_ext", nullptr, -1, methods
};

PyMODINIT_FUNC PyInit__svd_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
