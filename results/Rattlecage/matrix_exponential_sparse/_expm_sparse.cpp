#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <openblas/cblas.h>
#include <openblas/lapacke.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

static double mat_onenorm(int n, const double* M) {
    double mx = 0.0;
    for (int j = 0; j < n; ++j) {
        const double* col = M + (size_t)j * n;
        double s = 0.0;
        for (int i = 0; i < n; ++i) s += std::abs(col[i]);
        if (s > mx) mx = s;
    }
    return mx;
}

static PyObject* py_build_pade_pq(PyObject* self, PyObject* args) {
    int n = 0;
    PyObject *o_indptr, *o_indices, *o_data;
    if (!PyArg_ParseTuple(args, "iOOO", &n, &o_indptr, &o_indices, &o_data)) return nullptr;

    PyArrayObject* a_indptr = (PyArrayObject*)PyArray_FROM_OTF(o_indptr, NPY_INT32, NPY_ARRAY_C_CONTIGUOUS);
    PyArrayObject* a_indices = (PyArrayObject*)PyArray_FROM_OTF(o_indices, NPY_INT32, NPY_ARRAY_C_CONTIGUOUS);
    PyArrayObject* a_data = (PyArrayObject*)PyArray_FROM_OTF(o_data, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    if (!a_indptr || !a_indices || !a_data) {
        Py_XDECREF(a_indptr); Py_XDECREF(a_indices); Py_XDECREF(a_data);
        return nullptr;
    }

    const int32_t* indptr = (const int32_t*)PyArray_DATA(a_indptr);
    const int32_t* indices = (const int32_t*)PyArray_DATA(a_indices);
    const double* data = (const double*)PyArray_DATA(a_data);
    const size_t nn = (size_t)n * (size_t)n;

    // 1. A2 = A * A sparsely -> dense col-major
    std::vector<double> A2(nn, 0.0);
    for (int j = 0; j < n; ++j) {
        double* Cj = A2.data() + (size_t)j * n;
        for (int32_t p = indptr[j]; p < indptr[j + 1]; ++p) {
            int k = indices[p];
            double val = data[p];
            for (int32_t q = indptr[k]; q < indptr[k + 1]; ++q) {
                Cj[indices[q]] += data[q] * val;
            }
        }
    }

    size_t a2_nnz = 0;
    for (size_t i = 0; i < nn; ++i) if (A2[i] != 0.0) ++a2_nnz;

    std::vector<double> A4(nn), A6(nn);
    if (a2_nnz < nn / 6) {
        std::vector<int32_t> p2(n + 1, 0);
        std::vector<int32_t> r2; r2.reserve(a2_nnz);
        std::vector<double> d2; d2.reserve(a2_nnz);
        for (int j = 0; j < n; ++j) {
            const double* col = A2.data() + (size_t)j * n;
            for (int i = 0; i < n; ++i) {
                if (col[i] != 0.0) { r2.push_back(i); d2.push_back(col[i]); }
            }
            p2[j + 1] = (int32_t)r2.size();
        }
        std::memset(A4.data(), 0, nn * sizeof(double));
        for (int j = 0; j < n; ++j) {
            double* Cj = A4.data() + (size_t)j * n;
            for (int32_t p = p2[j]; p < p2[j + 1]; ++p) {
                int k = r2[p];
                double val = d2[p];
                for (int32_t q = p2[k]; q < p2[k + 1]; ++q) {
                    Cj[r2[q]] += d2[q] * val;
                }
            }
        }
        std::memset(A6.data(), 0, nn * sizeof(double));
        for (int j = 0; j < n; ++j) {
            const double* Bj = A4.data() + (size_t)j * n;
            double* Cj = A6.data() + (size_t)j * n;
            for (int k = 0; k < n; ++k) {
                double bkj = Bj[k];
                if (bkj == 0.0) continue;
                for (int32_t q = p2[k]; q < p2[k + 1]; ++q) {
                    Cj[r2[q]] += d2[q] * bkj;
                }
            }
        }
    } else {
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, A2.data(), n, A2.data(), n, 0.0, A4.data(), n);
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, A2.data(), n, A4.data(), n, 0.0, A6.data(), n);
    }

    // Exact Al-Mohy & Higham (2009) norm bounds matching scipy.sparse.linalg._expm
    double n4 = mat_onenorm(n, A4.data());
    double n6 = mat_onenorm(n, A6.data());
    double d4 = std::pow(n4, 0.25);
    double d6 = std::pow(n6, 1.0 / 6.0);
    double eta1 = std::max(d4, d6);

    int pade_deg = 13;
    int s = 0;
    std::vector<double> A8;
    if (eta1 < 1.495585217958292e-2) {
        pade_deg = 3;
    } else if (eta1 < 2.539398330063230e-1) {
        pade_deg = 5;
    } else {
        // Need d8 for Pade 7, 9, 13
        A8.resize(nn);
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, A4.data(), n, A4.data(), n, 0.0, A8.data(), n);
        double n8 = mat_onenorm(n, A8.data());
        double d8 = std::pow(n8, 0.125);
        double eta3 = std::max(d6, d8);
        if (eta3 < 9.504178996162932e-1) {
            pade_deg = 7;
        } else if (eta3 < 2.097847961257068e0) {
            pade_deg = 9;
        } else {
            pade_deg = 13;
            double d10 = std::pow(n4 * n6, 0.1); // tight upper bound for d10_loose
            double eta4 = std::max(d8, d10);
            double eta5 = std::min(eta3, eta4);
            if (eta5 > 4.25) {
                s = (int)std::ceil(std::log2(eta5 / 4.25));
                if (s < 0) s = 0;
            }
        }
    }

    auto spmm_scaled = [&](const double* B, double* C, double sc) {
        std::memset(C, 0, nn * sizeof(double));
        for (int j = 0; j < n; ++j) {
            const double* Bj = B + (size_t)j * n;
            double* Cj = C + (size_t)j * n;
            for (int k = 0; k < n; ++k) {
                double bkj = Bj[k];
                if (bkj == 0.0) continue;
                double alpha = bkj * sc;
                for (int32_t p = indptr[k]; p < indptr[k + 1]; ++p) {
                    Cj[indices[p]] += data[p] * alpha;
                }
            }
        }
    };

    std::vector<double> U(nn), V(nn), W(nn);
    const double scale = std::ldexp(1.0, -s);

    if (pade_deg == 3) {
        constexpr double b[] = {120.0, 60.0, 12.0, 1.0};
        for (size_t i = 0; i < nn; ++i) { W[i] = b[3] * A2[i]; V[i] = b[2] * A2[i]; }
        for (int i = 0; i < n; ++i) { W[(size_t)i * n + i] += b[1]; V[(size_t)i * n + i] += b[0]; }
        spmm_scaled(W.data(), U.data(), 1.0);
    } else if (pade_deg == 5) {
        constexpr double b[] = {30240.0, 15120.0, 3360.0, 420.0, 30.0, 1.0};
        for (size_t i = 0; i < nn; ++i) {
            W[i] = b[5] * A4[i] + b[3] * A2[i];
            V[i] = b[4] * A4[i] + b[2] * A2[i];
        }
        for (int i = 0; i < n; ++i) { W[(size_t)i * n + i] += b[1]; V[(size_t)i * n + i] += b[0]; }
        spmm_scaled(W.data(), U.data(), 1.0);
    } else if (pade_deg == 7) {
        constexpr double b[] = {17297280.0, 8648640.0, 1995840.0, 277200.0, 25200.0, 1512.0, 56.0, 1.0};
        for (size_t i = 0; i < nn; ++i) {
            W[i] = b[7] * A6[i] + b[5] * A4[i] + b[3] * A2[i];
            V[i] = b[6] * A6[i] + b[4] * A4[i] + b[2] * A2[i];
        }
        for (int i = 0; i < n; ++i) { W[(size_t)i * n + i] += b[1]; V[(size_t)i * n + i] += b[0]; }
        spmm_scaled(W.data(), U.data(), 1.0);
    } else if (pade_deg == 9) {
        constexpr double b[] = {17643225600.0, 8821612800.0, 2075673600.0, 302702400.0, 30270240.0, 2162160.0, 110880.0, 3960.0, 90.0, 1.0};
        for (size_t i = 0; i < nn; ++i) {
            W[i] = b[9] * A8[i] + b[7] * A6[i] + b[5] * A4[i] + b[3] * A2[i];
            V[i] = b[8] * A8[i] + b[6] * A6[i] + b[4] * A4[i] + b[2] * A2[i];
        }
        for (int i = 0; i < n; ++i) { W[(size_t)i * n + i] += b[1]; V[(size_t)i * n + i] += b[0]; }
        spmm_scaled(W.data(), U.data(), 1.0);
    } else {
        constexpr double b[] = {
            64764752532480000.0, 32382376266240000.0, 7771770303897600.0,
            1187353796428800.0, 129060195264000.0, 10559470521600.0,
            670442572800.0, 33522128640.0, 1323241920.0, 40840800.0,
            960960.0, 16380.0, 182.0, 1.0
        };
        double sc2 = scale * scale;
        double sc4 = sc2 * sc2;
        double sc6 = sc4 * sc2;
        std::vector<double> T(nn);
        const double c13 = b[13] * sc6, c11 = b[11] * sc4, c9 = b[9] * sc2;
        const double c7  = b[7]  * sc6, c5  = b[5]  * sc4, c3 = b[3] * sc2;
        for (size_t i = 0; i < nn; ++i) {
            T[i] = c13 * A6[i] + c11 * A4[i] + c9 * A2[i];
        }
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n, sc6, A6.data(), n, T.data(), n, 0.0, W.data(), n);
        for (size_t i = 0; i < nn; ++i) {
            W[i] += c7 * A6[i] + c5 * A4[i] + c3 * A2[i];
        }
        for (int i = 0; i < n; ++i) W[(size_t)i * n + i] += b[1];
        spmm_scaled(W.data(), U.data(), scale);

        const double c12 = b[12] * sc6, c10 = b[10] * sc4, c8 = b[8] * sc2;
        const double c6  = b[6]  * sc6, c4  = b[4]  * sc4, c2 = b[2] * sc2;
        for (size_t i = 0; i < nn; ++i) {
            T[i] = c12 * A6[i] + c10 * A4[i] + c8 * A2[i];
        }
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n, sc6, A6.data(), n, T.data(), n, 0.0, V.data(), n);
        for (size_t i = 0; i < nn; ++i) {
            V[i] += c6 * A6[i] + c4 * A4[i] + c2 * A2[i];
        }
        for (int i = 0; i < n; ++i) V[(size_t)i * n + i] += b[0];
    }

    std::vector<int32_t> q_indptr(n + 1, 0);
    std::vector<int32_t> q_indices;
    std::vector<double> q_data;
    q_indices.reserve(nn);
    q_data.reserve(nn);

    std::vector<int32_t> active_cols;
    active_cols.reserve(n);
    for (int j = 0; j < n; ++j) {
        const double* ucol = U.data() + (size_t)j * n;
        const double* vcol = V.data() + (size_t)j * n;
        if (indptr[j] < indptr[j + 1]) active_cols.push_back(j);
        for (int i = 0; i < n; ++i) {
            double qv = vcol[i] - ucol[i];
            if (qv != 0.0) {
                q_indices.push_back(i);
                q_data.push_back(qv);
            }
        }
        q_indptr[j + 1] = (int32_t)q_indices.size();
    }

    int n_act = (int)active_cols.size();
    npy_intp p_dims[2] = { n, n_act };
    PyObject* py_P = PyArray_EMPTY(2, p_dims, NPY_DOUBLE, 1);
    double* p_buf = (double*)PyArray_DATA((PyArrayObject*)py_P);
    for (int c = 0; c < n_act; ++c) {
        int j = active_cols[c];
        const double* ucol = U.data() + (size_t)j * n;
        const double* vcol = V.data() + (size_t)j * n;
        double* dst = p_buf + (size_t)c * n;
        for (int i = 0; i < n; ++i) dst[i] = vcol[i] + ucol[i];
    }

    Py_DECREF(a_indptr);
    Py_DECREF(a_indices);
    Py_DECREF(a_data);

    npy_intp q_nnz = (npy_intp)q_indices.size();
    npy_intp ip_len = (npy_intp)(n + 1);
    npy_intp act_len = (npy_intp)n_act;
    PyObject* py_qd = PyArray_SimpleNew(1, &q_nnz, NPY_DOUBLE);
    PyObject* py_qi = PyArray_SimpleNew(1, &q_nnz, NPY_INT32);
    PyObject* py_qp = PyArray_SimpleNew(1, &ip_len, NPY_INT32);
    PyObject* py_act = PyArray_SimpleNew(1, &act_len, NPY_INT32);
    if (q_nnz > 0) {
        std::memcpy(PyArray_DATA((PyArrayObject*)py_qd), q_data.data(), (size_t)q_nnz * sizeof(double));
        std::memcpy(PyArray_DATA((PyArrayObject*)py_qi), q_indices.data(), (size_t)q_nnz * sizeof(int32_t));
    }
    std::memcpy(PyArray_DATA((PyArrayObject*)py_qp), q_indptr.data(), (size_t)ip_len * sizeof(int32_t));
    if (n_act > 0) {
        std::memcpy(PyArray_DATA((PyArrayObject*)py_act), active_cols.data(), (size_t)n_act * sizeof(int32_t));
    }

    PyObject* tup = PyTuple_New(6);
    PyTuple_SET_ITEM(tup, 0, PyLong_FromLong(s));
    PyTuple_SET_ITEM(tup, 1, py_qd);
    PyTuple_SET_ITEM(tup, 2, py_qi);
    PyTuple_SET_ITEM(tup, 3, py_qp);
    PyTuple_SET_ITEM(tup, 4, py_P);
    PyTuple_SET_ITEM(tup, 5, py_act);
    return tup;
}

static PyObject* py_assemble_csc(PyObject* self, PyObject* args) {
    int n = 0;
    PyObject *o_X, *o_act;
    if (!PyArg_ParseTuple(args, "iOO", &n, &o_X, &o_act)) return nullptr;

    PyArrayObject* a_X = (PyArrayObject*)PyArray_FROM_OTF(o_X, NPY_DOUBLE, NPY_ARRAY_F_CONTIGUOUS);
    PyArrayObject* a_act = (PyArrayObject*)PyArray_FROM_OTF(o_act, NPY_INT32, NPY_ARRAY_C_CONTIGUOUS);
    if (!a_X || !a_act) {
        Py_XDECREF(a_X); Py_XDECREF(a_act);
        return nullptr;
    }

    const double* X = (const double*)PyArray_DATA(a_X);
    const int32_t* act = (const int32_t*)PyArray_DATA(a_act);
    int n_act = (int)PyArray_SIZE(a_act);

    std::vector<int> col_to_act(n, -1);
    for (int c = 0; c < n_act; ++c) col_to_act[act[c]] = c;

    std::vector<int32_t> indptr(n + 1, 0);
    std::vector<int32_t> indices;
    std::vector<double> data;
    indices.reserve((size_t)n * (size_t)n_act);
    data.reserve((size_t)n * (size_t)n_act);

    for (int j = 0; j < n; ++j) {
        int c = col_to_act[j];
        if (c == -1) {
            indices.push_back(j);
            data.push_back(1.0);
        } else {
            const double* col = X + (size_t)c * n;
            for (int i = 0; i < n; ++i) {
                double v = col[i];
                if (v != 0.0) {
                    indices.push_back(i);
                    data.push_back(v);
                }
            }
        }
        indptr[j + 1] = (int32_t)indices.size();
    }

    Py_DECREF(a_X);
    Py_DECREF(a_act);

    npy_intp nnz = (npy_intp)indices.size();
    npy_intp ip_len = (npy_intp)(n + 1);
    PyObject* py_d = PyArray_SimpleNew(1, &nnz, NPY_DOUBLE);
    PyObject* py_i = PyArray_SimpleNew(1, &nnz, NPY_INT32);
    PyObject* py_p = PyArray_SimpleNew(1, &ip_len, NPY_INT32);
    if (nnz > 0) {
        std::memcpy(PyArray_DATA((PyArrayObject*)py_d), data.data(), (size_t)nnz * sizeof(double));
        std::memcpy(PyArray_DATA((PyArrayObject*)py_i), indices.data(), (size_t)nnz * sizeof(int32_t));
    }
    std::memcpy(PyArray_DATA((PyArrayObject*)py_p), indptr.data(), (size_t)ip_len * sizeof(int32_t));

    PyObject* tup = PyTuple_New(3);
    PyTuple_SET_ITEM(tup, 0, py_d);
    PyTuple_SET_ITEM(tup, 1, py_i);
    PyTuple_SET_ITEM(tup, 2, py_p);
    return tup;
}

static PyMethodDef Methods[] = {
    {"build_pade_pq", py_build_pade_pq, METH_VARARGS, "Fast Pade P, Q builder"},
    {"assemble_csc", py_assemble_csc, METH_VARARGS, "Fast F-order dense to CSC assembly"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef mod = {
    PyModuleDef_HEAD_INIT, "_expm_sparse", nullptr, -1, Methods
};

} // namespace

PyMODINIT_FUNC PyInit__expm_sparse(void) {
    import_array();
    return PyModule_Create(&mod);
}
