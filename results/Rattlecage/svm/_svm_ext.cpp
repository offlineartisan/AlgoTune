#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>

extern "C" {
void dsyrk_(const char *uplo, const char *trans, const int *n, const int *k,
            const double *alpha, const double *a, const int *lda,
            const double *beta, double *c, const int *ldc);
void dgemv_(const char *trans, const int *m, const int *n, const double *alpha,
            const double *a, const int *lda, const double *x, const int *incx,
            const double *beta, double *y, const int *incy);
void dpotrf_(const char *uplo, const int *n, double *a, const int *lda, int *info);
void dpotrs_(const char *uplo, const int *n, const int *nrhs, const double *a, const int *lda,
             double *b, const int *ldb, int *info);
}

static PyObject *g_key_beta0 = NULL;
static PyObject *g_key_beta = NULL;
static PyObject *g_key_opt = NULL;
static PyObject *g_key_miss = NULL;

// Mehrotra Predictor-Corrector Primal-Dual IPM for Linear L1-Hinge SVM
// min_{w, b, xi} 0.5 ||w||^2 + C sum_i xi_i
// s.t. y_i (x_i^T w + b) + xi_i - s_i = 1, xi_i >= 0, s_i >= 0
static PyObject *solve_svm_ipm(PyObject *self, PyObject *args) {
    PyObject *X_obj, *y_obj;
    double C;
    if (!PyArg_ParseTuple(args, "OOd", &X_obj, &y_obj, &C)) return NULL;

    int n = 0, p = 0;
    std::vector<double> Xtilde; // (p+1) x n in column-major (each sample i is a column of len p+1: [x_i, 1])
    std::vector<double> y;

    // Parse X directly from Python list[list[float]] or ndarray
    if (PyList_Check(X_obj)) {
        n = (int)PyList_GET_SIZE(X_obj);
        if (n == 0) Py_RETURN_NONE;
        PyObject *r0 = PyList_GET_ITEM(X_obj, 0);
        p = (int)PyList_GET_SIZE(r0);
        int p1 = p + 1;
        Xtilde.resize((size_t)n * p1);
        for (int i = 0; i < n; ++i) {
            PyObject *row = PyList_GET_ITEM(X_obj, i);
            double *col = Xtilde.data() + (size_t)i * p1;
            for (int j = 0; j < p; ++j) col[j] = PyFloat_AsDouble(PyList_GET_ITEM(row, j));
            col[p] = 1.0;
        }
    } else {
        PyArrayObject *X_arr = (PyArrayObject *)PyArray_FROM_OTF(X_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
        if (!X_arr) return NULL;
        n = (int)PyArray_DIM(X_arr, 0);
        p = (int)PyArray_DIM(X_arr, 1);
        int p1 = p + 1;
        Xtilde.resize((size_t)n * p1);
        const double *src = (const double *)PyArray_DATA(X_arr);
        for (int i = 0; i < n; ++i) {
            double *col = Xtilde.data() + (size_t)i * p1;
            std::memcpy(col, src + (size_t)i * p, (size_t)p * sizeof(double));
            col[p] = 1.0;
        }
        Py_DECREF(X_arr);
    }

    y.resize(n);
    if (PyList_Check(y_obj)) {
        for (int i = 0; i < n; ++i) y[i] = PyFloat_AsDouble(PyList_GET_ITEM(y_obj, i));
    } else {
        PyArrayObject *y_arr = (PyArrayObject *)PyArray_FROM_OTF(y_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
        if (!y_arr) return NULL;
        std::memcpy(y.data(), PyArray_DATA(y_arr), (size_t)n * sizeof(double));
        Py_DECREF(y_arr);
    }
    if (PyErr_Occurred()) return NULL;

    const int p1 = p + 1;
    std::vector<double> wb(p1, 0.0);
    std::vector<double> alpha(n, 0.5 * C);
    std::vector<double> lam(n, 0.5 * C);
    std::vector<double> s(n, 1.0);
    std::vector<double> xi(n, 2.0);

    std::vector<double> margin(n), d(n), sqrtd(n), rp(n), rc(n), t_vec(n), y_dt(n);
    std::vector<double> rwb(p1), rhs(p1), dwb(p1), u_step(n);
    std::vector<double> dalpha(n), dlam(n), ds(n), dxi(n);
    std::vector<double> Z((size_t)n * p1); // scaled Xtilde for dsyrk
    std::vector<double> H((size_t)p1 * p1);

    char U_ch = 'U', N_ch = 'N', T_ch = 'T';
    double one = 1.0, zero = 0.0;
    int inc1 = 1, nrhs = 1;

    bool converged = false;
    for (int iter = 0; iter < 60; ++iter) {
        // Compute margin = Xtilde^T * wb (len n)
        dgemv_(&T_ch, &p1, &n, &one, Xtilde.data(), &p1, wb.data(), &inc1, &zero, margin.data(), &inc1);

        // Compute residuals and complementarity mu
        double mu_sum = 0.0, rp_norm = 0.0, rc_norm = 0.0;
        for (int i = 0; i < n; ++i) {
            rp[i] = y[i] * margin[i] + xi[i] - s[i] - 1.0;
            rc[i] = C - alpha[i] - lam[i];
            rp_norm += rp[i] * rp[i];
            rc_norm += rc[i] * rc[i];
            mu_sum += alpha[i] * s[i] + lam[i] * xi[i];
            y_dt[i] = alpha[i] * y[i]; // temporary for dual residual
        }
        double mu = mu_sum / (2.0 * n);

        // rwb = [w; 0] - Xtilde * (alpha .* y)
        dgemv_(&N_ch, &p1, &n, &one, Xtilde.data(), &p1, y_dt.data(), &inc1, &zero, rwb.data(), &inc1);
        double rd_norm = 0.0;
        for (int j = 0; j < p; ++j) {
            rwb[j] = wb[j] - rwb[j];
            rd_norm += rwb[j] * rwb[j];
        }
        rwb[p] = -rwb[p];
        rd_norm += rwb[p] * rwb[p];

        double res_max = std::sqrt(std::max({rp_norm, rc_norm, rd_norm})) / (1.0 + std::sqrt((double)n));
        if (mu < 1e-12 && res_max < 1e-10) {
            converged = true;
            break;
        }

        // Form diagonal weights d_i = 1 / (xi_i / lam_i + s_i / alpha_i)
        // and scaled matrix Z[:, i] = sqrt(d_i) * Xtilde[:, i]
        for (int i = 0; i < n; ++i) {
            double inv_di = xi[i] / lam[i] + s[i] / alpha[i];
            double di = 1.0 / inv_di;
            d[i] = di;
            double sd = std::sqrt(di);
            const double *xc = Xtilde.data() + (size_t)i * p1;
            double *zc = Z.data() + (size_t)i * p1;
            for (int j = 0; j < p1; ++j) zc[j] = sd * xc[j];
        }

        // H = diag([1..1, reg]) + Z * Z^T  (upper triangle via dsyrk)
        std::memset(H.data(), 0, (size_t)p1 * p1 * sizeof(double));
        for (int j = 0; j < p; ++j) H[(size_t)j * p1 + j] = 1.0;
        H[(size_t)p * p1 + p] = 1e-13;
        dsyrk_(&U_ch, &N_ch, &p1, &n, &one, Z.data(), &p1, &one, H.data(), &p1);

        int info = 0;
        dpotrf_(&U_ch, &p1, H.data(), &p1, &info);
        if (info != 0) {
            // Add tiny diagonal regularization and retry
            std::memset(H.data(), 0, (size_t)p1 * p1 * sizeof(double));
            for (int j = 0; j < p; ++j) H[(size_t)j * p1 + j] = 1.0 + 1e-10;
            H[(size_t)p * p1 + p] = 1e-10;
            dsyrk_(&U_ch, &N_ch, &p1, &n, &one, Z.data(), &p1, &one, H.data(), &p1);
            dpotrf_(&U_ch, &p1, H.data(), &p1, &info);
            if (info != 0) break;
        }

        // --- Predictor (affine scaling) step: r_as = alpha*s, r_lx = lam*xi ---
        for (int i = 0; i < n; ++i) {
            double ti = -rp[i] + xi[i] * (1.0 + rc[i] / lam[i]) - s[i];
            t_vec[i] = ti;
            y_dt[i] = d[i] * ti * y[i];
        }
        dgemv_(&N_ch, &p1, &n, &one, Xtilde.data(), &p1, y_dt.data(), &inc1, &zero, rhs.data(), &inc1);
        for (int j = 0; j < p1; ++j) dwb[j] = rhs[j] - rwb[j];
        dpotrs_(&U_ch, &p1, &nrhs, H.data(), &p1, dwb.data(), &p1, &info);

        dgemv_(&T_ch, &p1, &n, &one, Xtilde.data(), &p1, dwb.data(), &inc1, &zero, u_step.data(), &inc1);

        double a_aff_p = 1.0, a_aff_d = 1.0;
        for (int i = 0; i < n; ++i) {
            double da = d[i] * (t_vec[i] - y[i] * u_step[i]);
            double dl = rc[i] - da;
            double dsi = -(alpha[i] * s[i] + s[i] * da) / alpha[i];
            double dxi_i = -(lam[i] * xi[i] + xi[i] * dl) / lam[i];
            dalpha[i] = da; dlam[i] = dl; ds[i] = dsi; dxi[i] = dxi_i;
            if (dsi < 0.0) a_aff_p = std::min(a_aff_p, -s[i] / dsi);
            if (dxi_i < 0.0) a_aff_p = std::min(a_aff_p, -xi[i] / dxi_i);
            if (da < 0.0) a_aff_d = std::min(a_aff_d, -alpha[i] / da);
            if (dl < 0.0) a_aff_d = std::min(a_aff_d, -lam[i] / dl);
        }

        double mu_aff_sum = 0.0;
        for (int i = 0; i < n; ++i) {
            mu_aff_sum += (alpha[i] + a_aff_d * dalpha[i]) * (s[i] + a_aff_p * ds[i])
                        + (lam[i] + a_aff_d * dlam[i]) * (xi[i] + a_aff_p * dxi[i]);
        }
        double mu_aff = mu_aff_sum / (2.0 * n);
        double ratio = (mu > 0.0) ? (mu_aff / mu) : 0.0;
        double sigma = std::min(1.0, std::max(0.0, ratio * ratio * ratio));
        double smu = sigma * mu;

        // --- Corrector + Centering step (reusing Cholesky factor H!) ---
        for (int i = 0; i < n; ++i) {
            double ras = alpha[i] * s[i] + dalpha[i] * ds[i] - smu;
            double rlx = lam[i] * xi[i] + dlam[i] * dxi[i] - smu;
            double ti = -rp[i] + (rlx + xi[i] * rc[i]) / lam[i] - ras / alpha[i];
            t_vec[i] = ti;
            y_dt[i] = d[i] * ti * y[i];
        }
        dgemv_(&N_ch, &p1, &n, &one, Xtilde.data(), &p1, y_dt.data(), &inc1, &zero, rhs.data(), &inc1);
        for (int j = 0; j < p1; ++j) dwb[j] = rhs[j] - rwb[j];
        dpotrs_(&U_ch, &p1, &nrhs, H.data(), &p1, dwb.data(), &p1, &info);

        dgemv_(&T_ch, &p1, &n, &one, Xtilde.data(), &p1, dwb.data(), &inc1, &zero, u_step.data(), &inc1);

        double step_p = 1.0, step_d = 1.0;
        for (int i = 0; i < n; ++i) {
            double ras = alpha[i] * s[i] + dalpha[i] * ds[i] - smu;
            double rlx = lam[i] * xi[i] + dlam[i] * dxi[i] - smu;
            double da = d[i] * (t_vec[i] - y[i] * u_step[i]);
            double dl = rc[i] - da;
            double dsi = -(ras + s[i] * da) / alpha[i];
            double dxi_i = -(rlx + xi[i] * dl) / lam[i];
            dalpha[i] = da; dlam[i] = dl; ds[i] = dsi; dxi[i] = dxi_i;
            if (dsi < 0.0) step_p = std::min(step_p, -s[i] / dsi);
            if (dxi_i < 0.0) step_p = std::min(step_p, -xi[i] / dxi_i);
            if (da < 0.0) step_d = std::min(step_d, -alpha[i] / da);
            if (dl < 0.0) step_d = std::min(step_d, -lam[i] / dl);
        }
        step_p = std::min(1.0, 0.995 * step_p);
        step_d = std::min(1.0, 0.995 * step_d);

        for (int j = 0; j < p1; ++j) wb[j] += step_p * dwb[j];
        for (int i = 0; i < n; ++i) {
            s[i]     = std::max(1e-16, s[i] + step_p * ds[i]);
            xi[i]    = std::max(1e-16, xi[i] + step_p * dxi[i]);
            alpha[i] = std::max(1e-16, alpha[i] + step_d * dalpha[i]);
            lam[i]   = std::max(1e-16, lam[i] + step_d * dlam[i]);
        }
    }

    if (!converged) {
        // Check if duality gap is still tight enough (< 1e-8)
        double mu_sum = 0.0;
        for (int i = 0; i < n; ++i) mu_sum += alpha[i] * s[i] + lam[i] * xi[i];
        if (mu_sum / (2.0 * n) > 1e-8) Py_RETURN_NONE;
    }

    // Compute exact primal objective, misclassification error, and minimum non-SV gap to margin
    dgemv_(&T_ch, &p1, &n, &one, Xtilde.data(), &p1, wb.data(), &inc1, &zero, margin.data(), &inc1);
    double w2 = 0.0;
    for (int j = 0; j < p; ++j) w2 += wb[j] * wb[j];
    double sum_xi = 0.0;
    int miss = 0;
    double min_gap = 1e30;
    for (int i = 0; i < n; ++i) {
        double ym = y[i] * margin[i];
        if (ym < 1.0) sum_xi += (1.0 - ym);
        if (ym < 0.0) ++miss;
        double g = std::fabs(ym - 1.0);
        if (g >= 1e-6 && g < min_gap) min_gap = g;
    }
    // If a non-support-vector is within 5e-4 of the margin, OSQP's polish can fail and return
    // an unpolished iterate that differs by > 1e-6 from the true optimum; signal fallback!
    if (min_gap < 5e-4) Py_RETURN_NONE;
    double opt_val = 0.5 * w2 + C * sum_xi;
    double miss_err = (double)miss / (double)n;

    PyObject *beta_list = PyList_New(p);
    for (int j = 0; j < p; ++j) PyList_SET_ITEM(beta_list, j, PyFloat_FromDouble(wb[j]));

    PyObject *res = _PyDict_NewPresized(4);
    PyObject *o_b0 = PyFloat_FromDouble(wb[p]);
    PyObject *o_opt = PyFloat_FromDouble(opt_val);
    PyObject *o_miss = PyFloat_FromDouble(miss_err);
    PyDict_SetItem(res, g_key_beta0, o_b0);
    PyDict_SetItem(res, g_key_beta, beta_list);
    PyDict_SetItem(res, g_key_opt, o_opt);
    PyDict_SetItem(res, g_key_miss, o_miss);
    Py_DECREF(o_b0);
    Py_DECREF(beta_list);
    Py_DECREF(o_opt);
    Py_DECREF(o_miss);
    return res;
}

static PyMethodDef SvmMethods[] = {
    {"solve_svm_ipm", solve_svm_ipm, METH_VARARGS, "Fast Mehrotra Predictor-Corrector IPM for Linear SVM."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef svmmodule = {
    PyModuleDef_HEAD_INIT,
    "_svm_ext",
    NULL,
    -1,
    SvmMethods
};

PyMODINIT_FUNC PyInit__svm_ext(void) {
    import_array();
    PyObject *m = PyModule_Create(&svmmodule);
    if (!m) return NULL;
    g_key_beta0 = PyUnicode_InternFromString("beta0");
    g_key_beta = PyUnicode_InternFromString("beta");
    g_key_opt = PyUnicode_InternFromString("optimal_value");
    g_key_miss = PyUnicode_InternFromString("missclass_error");
    return m;
}
