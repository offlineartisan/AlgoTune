#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <algorithm>

/* Fortran BLAS / LAPACK declarations */
extern "C" {
void dpotrf_(const char *uplo, const int *n, double *a, const int *lda, int *info);
void dpotrs_(const char *uplo, const int *n, const int *nrhs, const double *a, const int *lda, double *b, const int *ldb, int *info);
void dtrsm_(const char *side, const char *uplo, const char *transa, const char *diag,
            const int *m, const int *n, const double *alpha, const double *a, const int *lda,
            double *b, const int *ldb);
void dtrsv_(const char *uplo, const char *trans, const char *diag,
            const int *n, const double *a, const int *lda, double *x, const int *incx);
void dsyrk_(const char *uplo, const char *trans, const int *n, const int *k,
            const double *alpha, const double *a, const int *lda,
            const double *beta, double *c, const int *ldc);
void dgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k,
            const double *alpha, const double *a, const int *lda,
            const double *b, const int *ldb, const double *beta, double *c, const int *ldc);
void dgemv_(const char *trans, const int *m, const int *n, const double *alpha,
            const double *a, const int *lda, const double *x, const int *incx,
            const double *beta, double *y, const int *incy);
}

static PyObject *k_P, *k_q, *k_G, *k_h, *k_A, *k_b, *k_sol, *k_obj;

static inline bool read_vec(PyObject *obj, std::vector<double> &out) {
    if (PyList_CheckExact(obj)) {
        Py_ssize_t n = PyList_GET_SIZE(obj);
        out.resize(n);
        for (Py_ssize_t i = 0; i < n; i++) {
            PyObject *it = PyList_GET_ITEM(obj, i);
            out[i] = PyFloat_CheckExact(it) ? PyFloat_AS_DOUBLE(it) : PyFloat_AsDouble(it);
        }
        return true;
    }
    PyObject *seq = PySequence_Fast(obj, "vec");
    if (!seq) return false;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    PyObject **items = PySequence_Fast_ITEMS(seq);
    out.resize(n);
    for (Py_ssize_t i = 0; i < n; i++) {
        out[i] = PyFloat_CheckExact(items[i]) ? PyFloat_AS_DOUBLE(items[i]) : PyFloat_AsDouble(items[i]);
    }
    Py_DECREF(seq);
    return true;
}

/* Read an r x c matrix into COLUMN-MAJOR buf (size r * c, buf[i + j * r] = M[i][j]) */
static inline bool read_mat_colmajor(PyObject *obj, int &rows, int &cols, std::vector<double> &out) {
    if (PyList_CheckExact(obj)) {
        rows = (int)PyList_GET_SIZE(obj);
        if (rows == 0) { cols = 0; out.clear(); return true; }
        PyObject *r0 = PyList_GET_ITEM(obj, 0);
        cols = PyList_CheckExact(r0) ? (int)PyList_GET_SIZE(r0) : (int)PySequence_Size(r0);
        out.resize((size_t)rows * (size_t)cols);
        for (int i = 0; i < rows; i++) {
            PyObject *row = PyList_GET_ITEM(obj, i);
            if (PyList_CheckExact(row)) {
                for (int j = 0; j < cols; j++) {
                    PyObject *it = PyList_GET_ITEM(row, j);
                    out[i + (size_t)j * rows] = PyFloat_CheckExact(it) ? PyFloat_AS_DOUBLE(it) : PyFloat_AsDouble(it);
                }
            } else {
                PyObject *rseq = PySequence_Fast(row, "row");
                PyObject **items = PySequence_Fast_ITEMS(rseq);
                for (int j = 0; j < cols; j++) out[i + (size_t)j * rows] = PyFloat_AsDouble(items[j]);
                Py_DECREF(rseq);
            }
        }
        return true;
    }
    PyObject *seq = PySequence_Fast(obj, "mat");
    if (!seq) return false;
    rows = (int)PySequence_Fast_GET_SIZE(seq);
    if (rows == 0) { cols = 0; out.clear(); Py_DECREF(seq); return true; }
    PyObject **ritems = PySequence_Fast_ITEMS(seq);
    PyObject *r0 = PySequence_Fast(ritems[0], "row0");
    cols = (int)PySequence_Fast_GET_SIZE(r0);
    Py_DECREF(r0);
    out.resize((size_t)rows * (size_t)cols);
    for (int i = 0; i < rows; i++) {
        PyObject *rseq = PySequence_Fast(ritems[i], "row");
        PyObject **items = PySequence_Fast_ITEMS(rseq);
        for (int j = 0; j < cols; j++) out[i + (size_t)j * rows] = PyFloat_AsDouble(items[j]);
        Py_DECREF(rseq);
    }
    Py_DECREF(seq);
    return true;
}

/* Read an r x c matrix TRANSPOSED into COLUMN-MAJOR buf (size c * r, buf[j + i * c] = M[i][j]) */
static inline bool read_mat_T_colmajor(PyObject *obj, int &rows, int &cols, std::vector<double> &out) {
    if (PyList_CheckExact(obj)) {
        rows = (int)PyList_GET_SIZE(obj);
        if (rows == 0) { cols = 0; out.clear(); return true; }
        PyObject *r0 = PyList_GET_ITEM(obj, 0);
        cols = PyList_CheckExact(r0) ? (int)PyList_GET_SIZE(r0) : (int)PySequence_Size(r0);
        out.resize((size_t)cols * (size_t)rows);
        for (int i = 0; i < rows; i++) {
            PyObject *row = PyList_GET_ITEM(obj, i);
            double *dst = out.data() + (size_t)i * cols;
            if (PyList_CheckExact(row)) {
                for (int j = 0; j < cols; j++) {
                    PyObject *it = PyList_GET_ITEM(row, j);
                    dst[j] = PyFloat_CheckExact(it) ? PyFloat_AS_DOUBLE(it) : PyFloat_AsDouble(it);
                }
            } else {
                PyObject *rseq = PySequence_Fast(row, "row");
                PyObject **items = PySequence_Fast_ITEMS(rseq);
                for (int j = 0; j < cols; j++) dst[j] = PyFloat_AsDouble(items[j]);
                Py_DECREF(rseq);
            }
        }
        return true;
    }
    std::vector<double> tmp;
    if (!read_mat_colmajor(obj, rows, cols, tmp)) return false;
    out.resize((size_t)cols * (size_t)rows);
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            out[j + (size_t)i * cols] = tmp[i + (size_t)j * rows];
    return true;
}

/*
 * Mehrotra Predictor-Corrector Primal-Dual IPM for Non-Negative Convex QP:
 *   minimize   0.5 * lam^T H lam + d^T lam
 *   subject to lam >= 0
 * where H is m x m symmetric PSD (column-major, lower triangle populated).
 * KKT: H lam + d - s = 0, lam >= 0, s >= 0, lam_i * s_i = 0.
 */
static bool solve_nnqp_ipm(int m, const double *H, const double *d, std::vector<double> &lam) {
    lam.assign(m, 1.0);
    std::vector<double> s(m, 1.0);
    std::vector<double> r_dual(m), K(m * m), rhs(m);
    std::vector<double> dlam_aff(m), ds_aff(m), dlam(m), ds(m);
    std::vector<double> Hlam(m);

    char uploL = 'L', transN = 'N';
    double one = 1.0, zero = 0.0;
    int inc1 = 1, nrhs1 = 1, info = 0;

    /* Copy full H for dgemv (symmetrize lower -> upper) */
    std::vector<double> Hfull(H, H + (size_t)m * m);
    for (int j = 0; j < m; j++)
        for (int i = j + 1; i < m; i++)
            Hfull[j + i * m] = Hfull[i + j * m];

    double norm_d = 0.0;
    for (int i = 0; i < m; i++) norm_d += d[i] * d[i];
    norm_d = sqrt(norm_d) + 1.0;

    for (int iter = 0; iter < 40; iter++) {
        /* r_dual = H * lam + d - s */
        dgemv_(&transN, &m, &m, &one, Hfull.data(), &m, lam.data(), &inc1, &zero, Hlam.data(), &inc1);
        double res_norm = 0.0, mu = 0.0;
        for (int i = 0; i < m; i++) {
            double r = Hlam[i] + d[i] - s[i];
            r_dual[i] = r;
            res_norm += r * r;
            mu += lam[i] * s[i];
        }
        mu /= (double)m;
        res_norm = sqrt(res_norm);

        if (res_norm < 1e-10 * norm_d && mu < 1e-11) {
            return true;
        }

        /* Form K = H + diag(s / lam) in lower triangle and Cholesky factor */
        memcpy(K.data(), Hfull.data(), (size_t)m * m * sizeof(double));
        for (int i = 0; i < m; i++) {
            K[i + i * m] += s[i] / lam[i] + 1e-13;
        }
        dpotrf_(&uploL, &m, K.data(), &m, &info);
        if (info != 0) {
            /* Add small regularization */
            memcpy(K.data(), Hfull.data(), (size_t)m * m * sizeof(double));
            for (int i = 0; i < m; i++) K[i + i * m] += s[i] / lam[i] + 1e-9;
            dpotrf_(&uploL, &m, K.data(), &m, &info);
            if (info != 0) return false;
        }

        /* Affine step:
         * H dlam - ds = -r_dual
         * s * dlam + lam * ds = -lam * s  =>  ds = -s - (s/lam) * dlam
         * (H + diag(s/lam)) dlam = -r_dual - s = -(H lam + d)
         */
        for (int i = 0; i < m; i++) dlam_aff[i] = -(Hlam[i] + d[i]);
        dpotrs_(&uploL, &m, &nrhs1, K.data(), &m, dlam_aff.data(), &m, &info);

        double a_p_aff = 1.0, a_d_aff = 1.0;
        for (int i = 0; i < m; i++) {
            ds_aff[i] = -s[i] - (s[i] / lam[i]) * dlam_aff[i];
            if (dlam_aff[i] < 0.0) a_p_aff = std::min(a_p_aff, -lam[i] / dlam_aff[i]);
            if (ds_aff[i] < 0.0)   a_d_aff = std::min(a_d_aff, -s[i] / ds_aff[i]);
        }

        double mu_aff = 0.0;
        for (int i = 0; i < m; i++) {
            mu_aff += (lam[i] + a_p_aff * dlam_aff[i]) * (s[i] + a_d_aff * ds_aff[i]);
        }
        mu_aff /= (double)m;
        double ratio = std::max(0.0, std::min(1.0, mu_aff / std::max(mu, 1e-30)));
        double sigma = ratio * ratio * ratio;

        /* Corrector step:
         * s * dlam + lam * ds = -lam * s - dlam_aff * ds_aff + sigma * mu
         * ds = (sigma * mu - lam * s - dlam_aff * ds_aff - s * dlam) / lam
         * (H + diag(s/lam)) dlam = -r_dual + (sigma * mu - lam * s - dlam_aff * ds_aff) / lam
         */
        double sm = sigma * mu;
        for (int i = 0; i < m; i++) {
            dlam[i] = -r_dual[i] + (sm - lam[i] * s[i] - dlam_aff[i] * ds_aff[i]) / lam[i];
        }
        dpotrs_(&uploL, &m, &nrhs1, K.data(), &m, dlam.data(), &m, &info);

        double a_p = 1.0, a_d = 1.0;
        for (int i = 0; i < m; i++) {
            ds[i] = (sm - lam[i] * s[i] - dlam_aff[i] * ds_aff[i] - s[i] * dlam[i]) / lam[i];
            if (dlam[i] < 0.0) a_p = std::min(a_p, -lam[i] / dlam[i]);
            if (ds[i] < 0.0)   a_d = std::min(a_d, -s[i] / ds[i]);
        }
        a_p = std::min(1.0, 0.995 * a_p);
        a_d = std::min(1.0, 0.995 * a_d);

        for (int i = 0; i < m; i++) {
            lam[i] += a_p * dlam[i];
            s[i] += a_d * ds[i];
        }
    }
    return false;
}

static PyObject *solve_qp(PyObject *self, PyObject *problem) {
    PyObject *P_obj = PyDict_GetItem(problem, k_P);
    PyObject *q_obj = PyDict_GetItem(problem, k_q);
    PyObject *G_obj = PyDict_GetItem(problem, k_G);
    PyObject *h_obj = PyDict_GetItem(problem, k_h);
    PyObject *A_obj = PyDict_GetItem(problem, k_A);
    PyObject *b_obj = PyDict_GetItem(problem, k_b);
    if (!P_obj || !q_obj || !G_obj || !h_obj || !A_obj || !b_obj) {
        Py_RETURN_NONE;
    }

    int n = 0, n2 = 0, m = 0, mg = 0, p = 0, pa = 0;
    std::vector<double> P, q, Gt, h, At, b;
    if (!read_mat_colmajor(P_obj, n, n2, P)) return NULL;
    if (!read_vec(q_obj, q)) return NULL;
    if (!read_mat_T_colmajor(G_obj, m, mg, Gt)) return NULL;
    if (!read_vec(h_obj, h)) return NULL;
    if (!read_mat_T_colmajor(A_obj, p, pa, At)) return NULL;
    if (!read_vec(b_obj, b)) return NULL;

    /* Symmetrize P */
    for (int j = 0; j < n; j++) {
        for (int i = j + 1; i < n; i++) {
            double avg = 0.5 * (P[i + j * n] + P[j + i * n]);
            P[i + j * n] = avg;
            P[j + i * n] = avg;
        }
    }
    /* Keep copy of P for objective evaluation */
    std::vector<double> L = P;

    char uploL = 'L', sideL = 'L', transN = 'N', transT = 'T', diagN = 'N';
    double one = 1.0, neg_one = -1.0, zero = 0.0;
    int inc1 = 1, info = 0;

    /* 1. Cholesky factor P = L * L^T */
    dpotrf_(&uploL, &n, L.data(), &n, &info);
    if (info != 0) Py_RETURN_NONE; /* Fall back if P is singular */

    /* 2. Solve L * uq = q, L * UA = A^T (n x p), L * UG = G^T (n x m) */
    std::vector<double> uq = q;
    dtrsv_(&uploL, &transN, &diagN, &n, L.data(), &n, uq.data(), &inc1);

    std::vector<double> UA = At;
    if (p > 0) {
        dtrsm_(&sideL, &uploL, &transN, &diagN, &n, &p, &one, L.data(), &n, UA.data(), &n);
    }
    std::vector<double> UG = Gt;
    if (m > 0) {
        dtrsm_(&sideL, &uploL, &transN, &diagN, &n, &m, &one, L.data(), &n, UG.data(), &n);
    }

    /* Compute b_tilde = b + UA^T * uq, h_tilde = h + UG^T * uq */
    std::vector<double> bt = b;
    if (p > 0) dgemv_(&transT, &n, &p, &one, UA.data(), &n, uq.data(), &inc1, &one, bt.data(), &inc1);
    std::vector<double> ht = h;
    if (m > 0) dgemv_(&transT, &n, &m, &one, UG.data(), &n, uq.data(), &inc1, &one, ht.data(), &inc1);

    /* 3. Eliminate equality constraints: SA = UA^T * UA = RA * RA^T */
    std::vector<double> RA, nu0, z0(n, 0.0), V;
    if (p > 0) {
        RA.assign((size_t)p * p, 0.0);
        dsyrk_(&uploL, &transT, &p, &n, &one, UA.data(), &n, &zero, RA.data(), &p);
        dpotrf_(&uploL, &p, RA.data(), &p, &info);
        if (info != 0) Py_RETURN_NONE; /* Rank-deficient A -> fallback */

        /* Solve RA * RA^T * nu0 = bt */
        nu0 = bt;
        int nrhs1 = 1;
        dpotrs_(&uploL, &p, &nrhs1, RA.data(), &p, nu0.data(), &p, &info);
        /* z0 = UA * nu0 */
        dgemv_(&transN, &n, &p, &one, UA.data(), &n, nu0.data(), &inc1, &zero, z0.data(), &inc1);
    }

    std::vector<double> z = z0;

    if (m > 0) {
        /* d_dual = ht - UG^T * z0 */
        std::vector<double> d_dual = ht;
        if (p > 0) {
            dgemv_(&transT, &n, &m, &neg_one, UG.data(), &n, z0.data(), &inc1, &one, d_dual.data(), &inc1);
        }

        double min_d = d_dual[0];
        for (int i = 1; i < m; i++) if (d_dual[i] < min_d) min_d = d_dual[i];

        if (min_d < -1e-11) {
            /* Form H = UG^T * UG - V^T * V (m x m, lower triangle) */
            std::vector<double> H((size_t)m * m, 0.0);
            dsyrk_(&uploL, &transT, &m, &n, &one, UG.data(), &n, &zero, H.data(), &m);
            if (p > 0) {
                /* V = RA^{-1} * (UA^T * UG)  (p x m) */
                V.resize((size_t)p * m);
                dgemm_(&transT, &transN, &p, &m, &n, &one, UA.data(), &n, UG.data(), &n, &zero, V.data(), &p);
                dtrsm_(&sideL, &uploL, &transN, &diagN, &p, &m, &one, RA.data(), &p, V.data(), &p);
                dsyrk_(&uploL, &transT, &m, &p, &neg_one, V.data(), &p, &one, H.data(), &m);
            }

            std::vector<double> lam;
            if (!solve_nnqp_ipm(m, H.data(), d_dual.data(), lam)) {
                Py_RETURN_NONE;
            }

            /* Recover z = z0 - UG * lam + UA * (RA^{-T} * (V * lam)) */
            dgemv_(&transN, &n, &m, &neg_one, UG.data(), &n, lam.data(), &inc1, &one, z.data(), &inc1);
            if (p > 0) {
                std::vector<double> vlam(p);
                dgemv_(&transN, &p, &m, &one, V.data(), &p, lam.data(), &inc1, &zero, vlam.data(), &inc1);
                dtrsv_(&uploL, &transT, &diagN, &p, RA.data(), &p, vlam.data(), &inc1);
                dgemv_(&transN, &n, &p, &one, UA.data(), &n, vlam.data(), &inc1, &one, z.data(), &inc1);
            }
        }
    }

    /* 4. Recover x: L^T x = z - uq */
    std::vector<double> x(n);
    for (int i = 0; i < n; i++) x[i] = z[i] - uq[i];
    dtrsv_(&uploL, &transT, &diagN, &n, L.data(), &n, x.data(), &inc1);

    /* 5. Verify feasibility directly: G x <= h + 1e-7 and |A x - b| <= 1e-7 */
    if (m > 0) {
        std::vector<double> gx(m);
        dgemv_(&transT, &n, &m, &one, Gt.data(), &n, x.data(), &inc1, &zero, gx.data(), &inc1);
        for (int i = 0; i < m; i++) {
            if (gx[i] - h[i] > 1e-7 || !isfinite(gx[i])) Py_RETURN_NONE;
        }
    }
    if (p > 0) {
        std::vector<double> ax(p);
        dgemv_(&transT, &n, &p, &one, At.data(), &n, x.data(), &inc1, &zero, ax.data(), &inc1);
        for (int i = 0; i < p; i++) {
            if (fabs(ax[i] - b[i]) > 1e-7 || !isfinite(ax[i])) Py_RETURN_NONE;
        }
    }

    /* 6. Compute objective = 0.5 * x^T P x + q^T x */
    std::vector<double> Px(n);
    dgemv_(&transN, &n, &n, &one, P.data(), &n, x.data(), &inc1, &zero, Px.data(), &inc1);
    double obj = 0.0;
    for (int i = 0; i < n; i++) obj += 0.5 * x[i] * Px[i] + q[i] * x[i];

    PyObject *xlist = PyList_New(n);
    for (int i = 0; i < n; i++) PyList_SET_ITEM(xlist, i, PyFloat_FromDouble(x[i]));
    PyObject *res = PyDict_New();
    PyDict_SetItem(res, k_sol, xlist); Py_DECREF(xlist);
    PyObject *oobj = PyFloat_FromDouble(obj);
    PyDict_SetItem(res, k_obj, oobj); Py_DECREF(oobj);
    return res;
}

static PyMethodDef methods[] = {
    {"solve", solve_qp, METH_O, "Solve strictly convex dense QP via dual Cholesky reduction + Mehrotra IPM"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_qp_ext", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__qp_ext(void) {
    PyObject *m = PyModule_Create(&moduledef);
    if (!m) return NULL;
    k_P = PyUnicode_InternFromString("P");
    k_q = PyUnicode_InternFromString("q");
    k_G = PyUnicode_InternFromString("G");
    k_h = PyUnicode_InternFromString("h");
    k_A = PyUnicode_InternFromString("A");
    k_b = PyUnicode_InternFromString("b");
    k_sol = PyUnicode_InternFromString("solution");
    k_obj = PyUnicode_InternFromString("objective");
    return m;
}
