#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <openblas/cblas.h>
#include <openblas/lapacke.h>
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>

static std::vector<double> g_Acol, g_Bcol, g_Blu, g_Ccol, g_V0, g_Bres;
static std::vector<float> g_C32, g_V32, g_Vlu, g_R32, g_E32, g_dV32, g_wr32, g_wi32;
static std::vector<lapack_int> g_ipiv;

static PyObject* solve_gen_eig_complex(PyObject* self, PyObject* args) {
    PyObject *A_obj, *B_obj;
    if (!PyArg_ParseTuple(args, "OO", &A_obj, &B_obj)) return NULL;

    PyArrayObject* a_arr = (PyArrayObject*)PyArray_FROM_OTF(A_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    PyArrayObject* b_arr = (PyArrayObject*)PyArray_FROM_OTF(B_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    if (!a_arr || !b_arr) { Py_XDECREF(a_arr); Py_XDECREF(b_arr); return NULL; }

    int n = (int)PyArray_DIM(a_arr, 0);
    if (n == 0) {
        Py_DECREF(a_arr); Py_DECREF(b_arr);
        PyObject* tup = PyTuple_New(2);
        PyTuple_SET_ITEM(tup, 0, PyList_New(0));
        PyTuple_SET_ITEM(tup, 1, PyList_New(0));
        return tup;
    }

    const double* A_row = (const double*)PyArray_DATA(a_arr);
    const double* B_row = (const double*)PyArray_DATA(b_arr);
    size_t nn = (size_t)n * n;

    if (g_Acol.size() < nn) {
        g_Acol.resize(nn); g_Bcol.resize(nn); g_Blu.resize(nn);
        g_Ccol.resize(nn); g_V0.resize(nn); g_Bres.resize(nn);
    }
    if (g_ipiv.size() < (size_t)n) g_ipiv.resize(n);

    double* A_col = g_Acol.data();
    double* B_col = g_Bcol.data();
    for (int i = 0; i < n; ++i) {
        const double* ra = A_row + (size_t)i * n;
        const double* rb = B_row + (size_t)i * n;
        for (int j = 0; j < n; ++j) {
            A_col[(size_t)j * n + i] = ra[j];
            B_col[(size_t)j * n + i] = rb[j];
        }
    }
    Py_DECREF(a_arr);
    Py_DECREF(b_arr);

    std::vector<double> wr(n), wi(n);
    double* V0 = g_V0.data();
    bool solved = false;

    // Fast path: C = B^{-1} A via dgetrf/dgetrs, then sgeev + Newton refinement!
    {
        double* B_lu = g_Blu.data();
        double* C_col = g_Ccol.data();
        std::memcpy(B_lu, B_col, nn * sizeof(double));
        std::memcpy(C_col, A_col, nn * sizeof(double));

        lapack_int info = LAPACKE_dgetrf(LAPACK_COL_MAJOR, n, n, B_lu, n, g_ipiv.data());
        // Quick diagonal pivot check instead of expensive O(n^2) dgecon
        bool b_ok = (info == 0);
        if (b_ok) {
            double max_d = 0.0, min_d = 1e300;
            for (int i = 0; i < n; ++i) {
                double av = std::abs(B_lu[(size_t)i * n + i]);
                if (av > max_d) max_d = av;
                if (av < min_d) min_d = av;
            }
            if (max_d == 0.0 || min_d / max_d < 1e-7) b_ok = false;
        }
        if (b_ok) {
            LAPACKE_dgetrs(LAPACK_COL_MAJOR, 'N', n, n, B_lu, n, g_ipiv.data(), C_col, n);

            if (n >= 64) {
                if (g_C32.size() < nn) {
                    g_C32.resize(nn); g_V32.resize(nn); g_Vlu.resize(nn);
                    g_R32.resize(nn); g_E32.resize(nn); g_dV32.resize(nn);
                }
                if (g_wr32.size() < (size_t)n) { g_wr32.resize(n); g_wi32.resize(n); }

                float* C32 = g_C32.data();
                float* V32 = g_V32.data();
                for (size_t i = 0; i < nn; ++i) C32[i] = (float)C_col[i];

                lapack_int sinfo = LAPACKE_sgeev(LAPACK_COL_MAJOR, 'N', 'V', n,
                                                 C32, n, g_wr32.data(), g_wi32.data(),
                                                 NULL, 1, V32, n);
                if (sinfo == 0) {
                    for (int i = 0; i < n; ++i) {
                        wr[i] = (double)g_wr32[i];
                        wi[i] = (double)g_wi32[i];
                    }
                    for (size_t i = 0; i < nn; ++i) V0[i] = (double)V32[i];

                    std::vector<int> boff, bsz;
                    boff.reserve(n); bsz.reserve(n);
                    for (int j = 0; j < n; ) {
                        if (wi[j] == 0.0) { boff.push_back(j); bsz.push_back(1); j += 1; }
                        else { boff.push_back(j); bsz.push_back(2); j += 2; }
                    }
                    int nb = (int)boff.size();

                    double* Bres = g_Bres.data();
                    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n,
                                1.0, C_col, n, V0, n, 0.0, Bres, n);
                    for (int b = 0; b < nb; ++b) {
                        int j = boff[b];
                        if (bsz[b] == 1) {
                            double lam = wr[j];
                            const double* v = V0 + (size_t)j * n;
                            double* bj = Bres + (size_t)j * n;
                            for (int i = 0; i < n; ++i) bj[i] -= lam * v[i];
                        } else {
                            double al = wr[j], be = wi[j];
                            const double* u = V0 + (size_t)j * n;
                            const double* w = V0 + (size_t)(j + 1) * n;
                            double* b0 = Bres + (size_t)j * n;
                            double* b1 = Bres + (size_t)(j + 1) * n;
                            for (int i = 0; i < n; ++i) {
                                b0[i] -= (al * u[i] - be * w[i]);
                                b1[i] -= (be * u[i] + al * w[i]);
                            }
                        }
                    }

                    float* Vlu = g_Vlu.data();
                    float* R32 = g_R32.data();
                    std::memcpy(Vlu, V32, nn * sizeof(float));
                    for (size_t i = 0; i < nn; ++i) R32[i] = (float)Bres[i];

                    lapack_int linfo = LAPACKE_sgesv(LAPACK_COL_MAJOR, n, n, Vlu, n, g_ipiv.data(), R32, n);
                    if (linfo == 0) {
                        float* E32 = g_E32.data();
                        std::memset(E32, 0, nn * sizeof(float));
                        bool ok = true;
                        double max_E = 0.0;

                        for (int b = 0; b < nb && ok; ++b) {
                            int cb = boff[b], sb = bsz[b];
                            double alb = wr[cb], beb = wi[cb];
                            for (int a = 0; a < nb; ++a) {
                                int ra = boff[a], sa = bsz[a];
                                if (a == b) {
                                    if (sa == 2) {
                                        if (std::abs(beb) < 1e-8) { ok = false; break; }
                                        double r00 = (double)R32[(size_t)cb * n + cb];
                                        double r10 = (double)R32[(size_t)cb * n + (cb + 1)];
                                        double r01 = (double)R32[(size_t)(cb + 1) * n + cb];
                                        double r11 = (double)R32[(size_t)(cb + 1) * n + (cb + 1)];
                                        double qr = (r01 + r10) / (4.0 * beb);
                                        double qi = (r00 - r11) / (4.0 * beb);
                                        E32[(size_t)cb * n + cb] = (float)qr;
                                        E32[(size_t)cb * n + (cb + 1)] = (float)(-qi);
                                        E32[(size_t)(cb + 1) * n + cb] = (float)(-qi);
                                        E32[(size_t)(cb + 1) * n + (cb + 1)] = (float)(-qr);
                                        max_E = std::max(max_E, std::max(std::abs(qr), std::abs(qi)));
                                    }
                                    continue;
                                }
                                double ala = wr[ra], bea = wi[ra];
                                if (sa == 1 && sb == 1) {
                                    double d = ala - alb;
                                    if (std::abs(d) < 1e-8) { ok = false; break; }
                                    double e = -(double)R32[(size_t)cb * n + ra] / d;
                                    E32[(size_t)cb * n + ra] = (float)e;
                                    max_E = std::max(max_E, std::abs(e));
                                } else if (sa == 2 && sb == 1) {
                                    double da = ala - alb;
                                    double den = da * da + bea * bea;
                                    if (den < 1e-12) { ok = false; break; }
                                    double inv = -1.0 / den;
                                    double r0 = (double)R32[(size_t)cb * n + ra];
                                    double r1 = (double)R32[(size_t)cb * n + (ra + 1)];
                                    double e0 = (da * r0 - bea * r1) * inv;
                                    double e1 = (bea * r0 + da * r1) * inv;
                                    E32[(size_t)cb * n + ra] = (float)e0;
                                    E32[(size_t)cb * n + (ra + 1)] = (float)e1;
                                    max_E = std::max(max_E, std::max(std::abs(e0), std::abs(e1)));
                                } else if (sa == 1 && sb == 2) {
                                    double db = ala - alb;
                                    double den = db * db + beb * beb;
                                    if (den < 1e-12) { ok = false; break; }
                                    double inv = -1.0 / den;
                                    double r0 = (double)R32[(size_t)cb * n + ra];
                                    double r1 = (double)R32[(size_t)(cb + 1) * n + ra];
                                    double e0 = (db * r0 - beb * r1) * inv;
                                    double e1 = (beb * r0 + db * r1) * inv;
                                    E32[(size_t)cb * n + ra] = (float)e0;
                                    E32[(size_t)(cb + 1) * n + ra] = (float)e1;
                                    max_E = std::max(max_E, std::max(std::abs(e0), std::abs(e1)));
                                } else {
                                    double r00 = (double)R32[(size_t)cb * n + ra];
                                    double r10 = (double)R32[(size_t)cb * n + (ra + 1)];
                                    double r01 = (double)R32[(size_t)(cb + 1) * n + ra];
                                    double r11 = (double)R32[(size_t)(cb + 1) * n + (ra + 1)];
                                    double hr00_r = 0.5 * (r00 + r11), hr00_i = 0.5 * (r01 - r10);
                                    double hr01_r = 0.5 * (r00 - r11), hr01_i = -0.5 * (r01 + r10);
                                    double d1r = ala - alb, d1i = bea - beb;
                                    double den1 = d1r * d1r + d1i * d1i;
                                    double d2r = ala - alb, d2i = bea + beb;
                                    double den2 = d2r * d2r + d2i * d2i;
                                    if (den1 < 1e-12 || den2 < 1e-12) { ok = false; break; }
                                    double pr = -(hr00_r * d1r + hr00_i * d1i) / den1;
                                    double pi = -(hr00_i * d1r - hr00_r * d1i) / den1;
                                    double qr = -(hr01_r * d2r + hr01_i * d2i) / den2;
                                    double qi = -(hr01_i * d2r - hr01_r * d2i) / den2;
                                    double e00 = pr + qr, e01 = pi - qi, e10 = -pi - qi, e11 = pr - qr;
                                    E32[(size_t)cb * n + ra] = (float)e00;
                                    E32[(size_t)cb * n + (ra + 1)] = (float)e10;
                                    E32[(size_t)(cb + 1) * n + ra] = (float)e01;
                                    E32[(size_t)(cb + 1) * n + (ra + 1)] = (float)e11;
                                    max_E = std::max(max_E, std::max(std::max(std::abs(e00), std::abs(e10)),
                                                                     std::max(std::abs(e01), std::abs(e11))));
                                }
                            }
                        }

                        if (ok && max_E < 5e-2) {
                            for (int b = 0; b < nb; ++b) {
                                int cb = boff[b];
                                if (bsz[b] == 1) {
                                    wr[cb] += (double)R32[(size_t)cb * n + cb];
                                } else {
                                    double r00 = (double)R32[(size_t)cb * n + cb];
                                    double r10 = (double)R32[(size_t)cb * n + (cb + 1)];
                                    double r01 = (double)R32[(size_t)(cb + 1) * n + cb];
                                    double r11 = (double)R32[(size_t)(cb + 1) * n + (cb + 1)];
                                    double dre = 0.5 * (r00 + r11);
                                    double dim = 0.5 * (r01 - r10);
                                    wr[cb] += dre; wr[cb + 1] += dre;
                                    wi[cb] += dim; wi[cb + 1] -= dim;
                                }
                            }
                            float* dV32 = g_dV32.data();
                            cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n,
                                        1.0f, V32, n, E32, n, 0.0f, dV32, n);
                            for (size_t i = 0; i < nn; ++i) V0[i] += (double)dV32[i];
                            solved = true;
                        }
                    }
                }
            }

            if (!solved) {
                lapack_int einfo = LAPACKE_dgeev(LAPACK_COL_MAJOR, 'N', 'V', n,
                                                 C_col, n, wr.data(), wi.data(),
                                                 NULL, 1, V0, n);
                if (einfo == 0) solved = true;
            }
        }
    }

    if (!solved) {
        double scale_B = std::sqrt(cblas_dnrm2((int)nn, B_col, 1));
        if (scale_B > 0.0) {
            cblas_dscal((int)nn, 1.0 / scale_B, A_col, 1);
            cblas_dscal((int)nn, 1.0 / scale_B, B_col, 1);
        }
        std::vector<double> beta(n);
        lapack_int ginfo = LAPACKE_dggev(LAPACK_COL_MAJOR, 'N', 'V', n,
                                         A_col, n, B_col, n,
                                         wr.data(), wi.data(), beta.data(),
                                         NULL, 1, V0, n);
        if (ginfo != 0) {
            PyErr_SetString(PyExc_RuntimeError, "dggev failed");
            return NULL;
        }
        for (int i = 0; i < n; ++i) {
            wr[i] /= beta[i];
            wi[i] /= beta[i];
        }
    }

    struct EigIdx {
        double re, im;
        int col;
        int kind;
    };
    std::vector<EigIdx> order;
    order.reserve(n);
    for (int j = 0; j < n; ) {
        if (wi[j] == 0.0) {
            order.push_back({wr[j], 0.0, j, 0});
            j += 1;
        } else {
            order.push_back({wr[j], wi[j], j, 1});
            order.push_back({wr[j + 1], wi[j + 1], j, -1});
            j += 2;
        }
    }
    std::sort(order.begin(), order.end(), [](const EigIdx& a, const EigIdx& b) {
        if (a.re != b.re) return a.re > b.re;
        return a.im > b.im;
    });

    PyObject* eval_list = PyList_New(n);
    PyObject* evec_list = PyList_New(n);
    if (!eval_list || !evec_list) {
        Py_XDECREF(eval_list); Py_XDECREF(evec_list);
        return NULL;
    }

    for (int idx = 0; idx < n; ++idx) {
        const auto& e = order[idx];
        PyList_SET_ITEM(eval_list, idx, PyComplex_FromDoubles(e.re, e.im));
        PyObject* vec = PyList_New(n);
        if (!vec) { Py_DECREF(eval_list); Py_DECREF(evec_list); return NULL; }
        if (e.kind == 0) {
            const double* col = V0 + (size_t)e.col * n;
            double n2 = 0.0;
            for (int i = 0; i < n; ++i) n2 += col[i] * col[i];
            double inv = (n2 > 1e-30) ? (1.0 / std::sqrt(n2)) : 1.0;
            for (int i = 0; i < n; ++i) {
                PyList_SET_ITEM(vec, i, PyComplex_FromDoubles(col[i] * inv, 0.0));
            }
        } else {
            const double* cr = V0 + (size_t)e.col * n;
            const double* ci = V0 + (size_t)(e.col + 1) * n;
            double sgn = (e.kind == 1) ? 1.0 : -1.0;
            double n2 = 0.0;
            for (int i = 0; i < n; ++i) n2 += cr[i] * cr[i] + ci[i] * ci[i];
            double inv = (n2 > 1e-30) ? (1.0 / std::sqrt(n2)) : 1.0;
            double inv_s = inv * sgn;
            for (int i = 0; i < n; ++i) {
                PyList_SET_ITEM(vec, i, PyComplex_FromDoubles(cr[i] * inv, ci[i] * inv_s));
            }
        }
        PyList_SET_ITEM(evec_list, idx, vec);
    }

    PyObject* tup = PyTuple_New(2);
    PyTuple_SET_ITEM(tup, 0, eval_list);
    PyTuple_SET_ITEM(tup, 1, evec_list);
    return tup;
}

static PyMethodDef Methods[] = {
    {"solve_gen_eig_complex", solve_gen_eig_complex, METH_VARARGS, "Fast B^{-1}A + sgeev + Newton refinement."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_gen_eigenvectors_complex_ext",
    NULL,
    -1,
    Methods
};

PyMODINIT_FUNC PyInit__gen_eigenvectors_complex_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
