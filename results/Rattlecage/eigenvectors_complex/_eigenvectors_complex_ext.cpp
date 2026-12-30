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

static std::vector<double> g_Acol, g_V0, g_B;
static std::vector<float> g_A32, g_V32, g_Vlu, g_R32, g_E32, g_dV32, g_wr32, g_wi32, g_swork;
static std::vector<lapack_int> g_ipiv;

static PyObject* solve_eigenvectors_complex(PyObject* self, PyObject* args) {
    PyObject* A_obj;
    if (!PyArg_ParseTuple(args, "O", &A_obj)) return NULL;

    PyArrayObject* arr = (PyArrayObject*)PyArray_FROM_OTF(A_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    if (!arr) return NULL;
    int n = (int)PyArray_DIM(arr, 0);
    if (n == 0) {
        Py_DECREF(arr);
        return PyList_New(0);
    }

    const double* __restrict__ A_row = (const double*)PyArray_DATA(arr);
    size_t nn = (size_t)n * n;

    if (g_Acol.size() < nn) g_Acol.resize(nn);
    if (g_V0.size() < nn) g_V0.resize(nn);
    double* __restrict__ A_col = g_Acol.data();
    double* __restrict__ V0 = g_V0.data();

    // Tiled 16x16 transpose A_row -> A_col (and simultaneously A32 if n >= 64!)
    if (n >= 64) {
        if (g_A32.size() < nn) {
            g_A32.resize(nn); g_V32.resize(nn); g_Vlu.resize(nn);
            g_R32.resize(nn); g_E32.resize(nn); g_dV32.resize(nn);
        }
        float* __restrict__ A32 = g_A32.data();
        for (int i0 = 0; i0 < n; i0 += 16) {
            int i1 = std::min(i0 + 16, n);
            for (int j0 = 0; j0 < n; j0 += 16) {
                int j1 = std::min(j0 + 16, n);
                for (int i = i0; i < i1; ++i) {
                    const double* r = A_row + (size_t)i * n;
                    for (int j = j0; j < j1; ++j) {
                        double v = r[j];
                        A_col[(size_t)j * n + i] = v;
                        A32[(size_t)j * n + i] = (float)v;
                    }
                }
            }
        }
    } else {
        for (int i = 0; i < n; ++i) {
            const double* r = A_row + (size_t)i * n;
            for (int j = 0; j < n; ++j) A_col[(size_t)j * n + i] = r[j];
        }
    }
    Py_DECREF(arr);

    std::vector<double> wr(n), wi(n);
    bool used_fast = false;

    if (n >= 64) {
        if (g_wr32.size() < (size_t)n) {
            g_wr32.resize(n); g_wi32.resize(n); g_ipiv.resize(n);
        }
        if (g_B.size() < nn) g_B.resize(nn);

        float* A32 = g_A32.data();
        float* V32 = g_V32.data();

        // Direct Fortran sgeev_ with persistent workspace (avoids malloc/free + query overhead!)
        int lwork = std::max(64 * n, (int)g_swork.size());
        if ((int)g_swork.size() < lwork) g_swork.resize(lwork);
        char jobvl = 'N', jobvr = 'V';
        int ldvl = 1, info = 0;
        sgeev_(&jobvl, &jobvr, &n, A32, &n, g_wr32.data(), g_wi32.data(),
               NULL, &ldvl, V32, &n, g_swork.data(), &lwork, &info, 1, 1);

        if (info == 0) {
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

            // B = A * V0 - V0 * D0 in float64
            double* __restrict__ B = g_B.data();
            cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n,
                        1.0, A_col, n, V0, n, 0.0, B, n);
            for (int b = 0; b < nb; ++b) {
                int j = boff[b];
                if (bsz[b] == 1) {
                    double lam = wr[j];
                    const double* __restrict__ v = V0 + (size_t)j * n;
                    double* __restrict__ bj = B + (size_t)j * n;
                    for (int i = 0; i < n; ++i) bj[i] -= lam * v[i];
                } else {
                    double al = wr[j], be = wi[j];
                    const double* __restrict__ u = V0 + (size_t)j * n;
                    const double* __restrict__ w = V0 + (size_t)(j + 1) * n;
                    double* __restrict__ b0 = B + (size_t)j * n;
                    double* __restrict__ b1 = B + (size_t)(j + 1) * n;
                    for (int i = 0; i < n; ++i) {
                        b0[i] -= (al * u[i] - be * w[i]);
                        b1[i] -= (be * u[i] + al * w[i]);
                    }
                }
            }

            float* Vlu = g_Vlu.data();
            float* R32 = g_R32.data();
            std::memcpy(Vlu, V32, nn * sizeof(float));
            for (size_t i = 0; i < nn; ++i) R32[i] = (float)B[i];

            lapack_int sinfo = LAPACKE_sgesv(LAPACK_COL_MAJOR, n, n, Vlu, n, g_ipiv.data(), R32, n);
            if (sinfo == 0) {
                float* __restrict__ E32 = g_E32.data();
                bool ok = true;
                float max_E = 0.0f;

                for (int b = 0; b < nb && ok; ++b) {
                    int cb = boff[b], sb = bsz[b];
                    float alb = g_wr32[cb], beb = g_wi32[cb];
                    const float* R_b0 = R32 + (size_t)cb * n;
                    const float* R_b1 = (sb == 2) ? (R32 + (size_t)(cb + 1) * n) : NULL;
                    float* E_b0 = E32 + (size_t)cb * n;
                    float* E_b1 = (sb == 2) ? (E32 + (size_t)(cb + 1) * n) : NULL;

                    for (int a = 0; a < nb; ++a) {
                        int ra = boff[a], sa = bsz[a];
                        if (a == b) {
                            if (sa == 1) {
                                E_b0[ra] = 0.0f;
                            } else {
                                if (std::abs(beb) < 1e-7f) { ok = false; break; }
                                float r00 = R_b0[ra], r10 = R_b0[ra + 1];
                                float r01 = R_b1[ra], r11 = R_b1[ra + 1];
                                float inv4b = 0.25f / beb;
                                float qr = (r01 + r10) * inv4b;
                                float qi = (r00 - r11) * inv4b;
                                E_b0[ra] = qr;
                                E_b0[ra + 1] = -qi;
                                E_b1[ra] = -qi;
                                E_b1[ra + 1] = -qr;
                                max_E = std::max(max_E, std::max(std::abs(qr), std::abs(qi)));
                            }
                            continue;
                        }
                        float ala = g_wr32[ra], bea = g_wi32[ra];
                        if (sa == 1 && sb == 1) {
                            float d = ala - alb;
                            if (std::abs(d) < 1e-7f) { ok = false; break; }
                            float e = -R_b0[ra] / d;
                            E_b0[ra] = e;
                            max_E = std::max(max_E, std::abs(e));
                        } else if (sa == 2 && sb == 1) {
                            float da = ala - alb;
                            float den = da * da + bea * bea;
                            if (den < 1e-12f) { ok = false; break; }
                            float inv = -1.0f / den;
                            float r0 = R_b0[ra], r1 = R_b0[ra + 1];
                            float e0 = (da * r0 - bea * r1) * inv;
                            float e1 = (bea * r0 + da * r1) * inv;
                            E_b0[ra] = e0; E_b0[ra + 1] = e1;
                            max_E = std::max(max_E, std::max(std::abs(e0), std::abs(e1)));
                        } else if (sa == 1 && sb == 2) {
                            float db = ala - alb;
                            float den = db * db + beb * beb;
                            if (den < 1e-12f) { ok = false; break; }
                            float inv = -1.0f / den;
                            float r0 = R_b0[ra], r1 = R_b1[ra];
                            float e0 = (db * r0 - beb * r1) * inv;
                            float e1 = (beb * r0 + db * r1) * inv;
                            E_b0[ra] = e0; E_b1[ra] = e1;
                            max_E = std::max(max_E, std::max(std::abs(e0), std::abs(e1)));
                        } else {
                            float r00 = R_b0[ra], r10 = R_b0[ra + 1];
                            float r01 = R_b1[ra], r11 = R_b1[ra + 1];
                            float hr00_r = 0.5f * (r00 + r11), hr00_i = 0.5f * (r01 - r10);
                            float hr01_r = 0.5f * (r00 - r11), hr01_i = -0.5f * (r01 + r10);
                            float dr = ala - alb;
                            float d1i = bea - beb, d2i = bea + beb;
                            float den1 = dr * dr + d1i * d1i;
                            float den2 = dr * dr + d2i * d2i;
                            if (den1 < 1e-12f || den2 < 1e-12f) { ok = false; break; }
                            float inv1 = -1.0f / den1, inv2 = -1.0f / den2;
                            float pr = (hr00_r * dr + hr00_i * d1i) * inv1;
                            float pi = (hr00_i * dr - hr00_r * d1i) * inv1;
                            float qr = (hr01_r * dr + hr01_i * d2i) * inv2;
                            float qi = (hr01_i * dr - hr01_r * d2i) * inv2;
                            float e00 = pr + qr, e01 = pi - qi, e10 = -pi - qi, e11 = pr - qr;
                            E_b0[ra] = e00; E_b0[ra + 1] = e10;
                            E_b1[ra] = e01; E_b1[ra + 1] = e11;
                            max_E = std::max(max_E, std::max(std::max(std::abs(e00), std::abs(e10)),
                                                             std::max(std::abs(e01), std::abs(e11))));
                        }
                    }
                }

                if (ok && max_E < 5e-2f) {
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
                    used_fast = true;
                }
            }
        }
    }

    if (!used_fast) {
        lapack_int info = LAPACKE_dgeev(LAPACK_COL_MAJOR, 'N', 'V', n,
                                        A_col, n, wr.data(), wi.data(),
                                        NULL, 1, V0, n);
        if (info != 0) {
            PyErr_SetString(PyExc_RuntimeError, "dgeev failed");
            return NULL;
        }
    }

    // Pre-normalize each column/pair ONCE in-place!
    for (int j = 0; j < n; ) {
        if (wi[j] == 0.0) {
            double* col = V0 + (size_t)j * n;
            double n2 = cblas_dnrm2(n, col, 1);
            if (n2 > 1e-12) cblas_dscal(n, 1.0 / n2, col, 1);
            j += 1;
        } else {
            double* cr = V0 + (size_t)j * n;
            double* ci = V0 + (size_t)(j + 1) * n;
            double n2 = 0.0;
            for (int i = 0; i < n; ++i) n2 += cr[i] * cr[i] + ci[i] * ci[i];
            if (n2 > 1e-24) {
                double inv = 1.0 / std::sqrt(n2);
                cblas_dscal(n, inv, cr, 1);
                cblas_dscal(n, inv, ci, 1);
            }
            j += 2;
        }
    }

    struct EigIdx { double re, im; int col, kind; };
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

    PyObject* out_list = PyList_New(n);
    if (!out_list) return NULL;
    for (int idx = 0; idx < n; ++idx) {
        const auto& e = order[idx];
        PyObject* vec = PyList_New(n);
        if (!vec) { Py_DECREF(out_list); return NULL; }
        PyObject** items = ((PyListObject*)vec)->ob_item;
        if (e.kind == 0) {
            const double* col = V0 + (size_t)e.col * n;
            for (int i = 0; i < n; ++i) items[i] = PyFloat_FromDouble(col[i]);
        } else if (e.kind == 1) {
            const double* cr = V0 + (size_t)e.col * n;
            const double* ci = V0 + (size_t)(e.col + 1) * n;
            for (int i = 0; i < n; ++i) items[i] = PyComplex_FromDoubles(cr[i], ci[i]);
        } else {
            const double* cr = V0 + (size_t)e.col * n;
            const double* ci = V0 + (size_t)(e.col + 1) * n;
            for (int i = 0; i < n; ++i) items[i] = PyComplex_FromDoubles(cr[i], -ci[i]);
        }
        PyList_SET_ITEM(out_list, idx, vec);
    }

    return out_list;
}

static PyMethodDef Methods[] = {
    {"solve_eigenvectors_complex", solve_eigenvectors_complex, METH_VARARGS, "Fast sgeev + real mixed-precision Newton refinement."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_eigenvectors_complex_ext",
    NULL,
    -1,
    Methods
};

PyMODINIT_FUNC PyInit__eigenvectors_complex_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
