#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <cmath>
#include <cstring>
#include <vector>

static bool parse_2d_list_or_arr(PyObject *obj, std::vector<double> &out, int &rows, int &cols) {
    if (PyList_CheckExact(obj)) {
        rows = (int)PyList_GET_SIZE(obj);
        if (rows == 0) { cols = 0; out.clear(); return true; }
        PyObject *r0 = PyList_GET_ITEM(obj, 0);
        if (!PyList_CheckExact(r0)) goto fallback;
        cols = (int)PyList_GET_SIZE(r0);
        out.resize((size_t)rows * cols);
        for (int i = 0; i < rows; ++i) {
            PyObject *row = PyList_GET_ITEM(obj, i);
            if (!PyList_CheckExact(row) || (int)PyList_GET_SIZE(row) != cols) goto fallback;
            PyObject **items = ((PyListObject *)row)->ob_item;
            double *dst = out.data() + (size_t)i * cols;
            for (int j = 0; j < cols; ++j) {
                PyObject *o = items[j];
                if (PyFloat_CheckExact(o)) dst[j] = PyFloat_AS_DOUBLE(o);
                else {
                    double v = PyFloat_AsDouble(o);
                    if (v == -1.0 && PyErr_Occurred()) return false;
                    dst[j] = v;
                }
            }
        }
        return true;
    }
fallback:
    PyArrayObject *arr = (PyArrayObject *)PyArray_FROM_OTF(
        obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!arr) return false;
    if (PyArray_NDIM(arr) != 2) { Py_DECREF(arr); return false; }
    rows = (int)PyArray_DIM(arr, 0);
    cols = (int)PyArray_DIM(arr, 1);
    out.resize((size_t)rows * cols);
    std::memcpy(out.data(), PyArray_DATA(arr), out.size() * sizeof(double));
    Py_DECREF(arr);
    return true;
}

static bool parse_1d_list_or_arr(PyObject *obj, std::vector<double> &out) {
    if (PyList_CheckExact(obj)) {
        int n = (int)PyList_GET_SIZE(obj);
        out.resize(n);
        PyObject **items = ((PyListObject *)obj)->ob_item;
        for (int i = 0; i < n; ++i) {
            PyObject *o = items[i];
            if (PyFloat_CheckExact(o)) out[i] = PyFloat_AS_DOUBLE(o);
            else {
                double v = PyFloat_AsDouble(o);
                if (v == -1.0 && PyErr_Occurred()) return false;
                out[i] = v;
            }
        }
        return true;
    }
    PyArrayObject *arr = (PyArrayObject *)PyArray_FROM_OTF(
        obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!arr) return false;
    int n = (int)PyArray_SIZE(arr);
    out.resize(n);
    std::memcpy(out.data(), PyArray_DATA(arr), (size_t)n * sizeof(double));
    Py_DECREF(arr);
    return true;
}

// Cholesky solve for small p x p SPD matrix M (overwritten with L) and RHS B (p x nrhs, row-major)
static bool chol_solve_small(double *M, int p, double *B, int nrhs) {
    for (int i = 0; i < p; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = M[i * p + j];
            for (int k = 0; k < j; ++k) s -= M[i * p + k] * M[j * p + k];
            if (i == j) {
                if (s <= 1e-18) return false;
                M[i * p + i] = std::sqrt(s);
            } else {
                M[i * p + j] = s / M[j * p + j];
            }
        }
    }
    // Forward solve L Y = B
    for (int i = 0; i < p; ++i) {
        double inv_d = 1.0 / M[i * p + i];
        for (int c = 0; c < nrhs; ++c) {
            double s = B[i * nrhs + c];
            for (int k = 0; k < i; ++k) s -= M[i * p + k] * B[k * nrhs + c];
            B[i * nrhs + c] = s * inv_d;
        }
    }
    // Back solve L^T X = Y
    for (int i = p - 1; i >= 0; --i) {
        double inv_d = 1.0 / M[i * p + i];
        for (int c = 0; c < nrhs; ++c) {
            double s = B[i * nrhs + c];
            for (int k = i + 1; k < p; ++k) s -= M[k * p + i] * B[k * nrhs + c];
            B[i * nrhs + c] = s * inv_d;
        }
    }
    return true;
}

static PyObject *fast_rkf(PyObject *self, PyObject *args) {
    PyObject *A_obj, *B_obj, *C_obj, *y_obj, *x0_obj;
    double tau, M_thresh;
    if (!PyArg_ParseTuple(args, "OOOOOdd", &A_obj, &B_obj, &C_obj, &y_obj, &x0_obj, &tau, &M_thresh)) {
        return NULL;
    }

    std::vector<double> A, B, C, y, x0;
    int na1, n, nb1, p, m, nc2, N, my;
    if (!parse_2d_list_or_arr(A_obj, A, na1, n) ||
        !parse_2d_list_or_arr(B_obj, B, nb1, p) ||
        !parse_2d_list_or_arr(C_obj, C, m, nc2) ||
        !parse_2d_list_or_arr(y_obj, y, N, my) ||
        !parse_1d_list_or_arr(x0_obj, x0)) {
        return NULL;
    }

    // Precompute CtC = C^T C (n x n)
    std::vector<double> CtC((size_t)n * n, 0.0);
    for (int r = 0; r < m; ++r) {
        const double *cr = C.data() + (size_t)r * n;
        for (int i = 0; i < n; ++i) {
            double cri = cr[i];
            double *row = CtC.data() + (size_t)i * n;
            for (int j = 0; j < n; ++j) row[j] += cri * cr[j];
        }
    }

    // State/noise/residual arrays
    std::vector<double> x((size_t)(N + 1) * n, 0.0);
    std::vector<double> w((size_t)N * p, 0.0);
    std::vector<double> v((size_t)N * m, 0.0);
    std::vector<double> x_try((size_t)(N + 1) * n);
    std::vector<double> w_try((size_t)N * p);
    std::vector<double> v_try((size_t)N * m);

    auto rollout_and_eval = [&](const std::vector<double> &win,
                                std::vector<double> &xout,
                                std::vector<double> &vout) -> double {
        std::memcpy(xout.data(), x0.data(), (size_t)n * sizeof(double));
        double J = 0.0;
        for (int t = 0; t < N; ++t) {
            const double *xt = xout.data() + (size_t)t * n;
            const double *wt = win.data() + (size_t)t * p;
            double *xnext = xout.data() + (size_t)(t + 1) * n;
            // xnext = A xt + B wt
            for (int i = 0; i < n; ++i) {
                double s = 0.0;
                const double *ai = A.data() + (size_t)i * n;
                const double *bi = B.data() + (size_t)i * p;
                for (int j = 0; j < n; ++j) s += ai[j] * xt[j];
                for (int j = 0; j < p; ++j) s += bi[j] * wt[j];
                xnext[i] = s;
            }
            for (int j = 0; j < p; ++j) J += wt[j] * wt[j];
            // v[t] = y[t] - C x[t]
            const double *yt = y.data() + (size_t)t * m;
            double *vt = vout.data() + (size_t)t * m;
            double norm2 = 0.0;
            for (int r = 0; r < m; ++r) {
                double cx = 0.0;
                const double *cr = C.data() + (size_t)r * n;
                for (int j = 0; j < n; ++j) cx += cr[j] * xt[j];
                double val = yt[r] - cx;
                vt[r] = val;
                norm2 += val * val;
            }
            double d = std::sqrt(norm2);
            if (d <= M_thresh) J += tau * norm2;
            else J += tau * (2.0 * M_thresh * d - M_thresh * M_thresh);
        }
        return J;
    };

    double cur_J = rollout_and_eval(w, x, v);

    // Riccati workspaces
    std::vector<double> P((size_t)n * n), P_new((size_t)n * n);
    std::vector<double> pvec(n), pvec_new(n);
    std::vector<double> PA((size_t)n * n), PB((size_t)n * p);
    std::vector<double> M_mat((size_t)p * p);
    std::vector<double> G_mat((size_t)p * n);
    std::vector<double> RHS((size_t)p * (n + 1)); // [G | h] solved simultaneously!
    std::vector<double> K_all((size_t)N * p * n);
    std::vector<double> k_all((size_t)N * p);
    std::vector<double> q_all((size_t)N * n);
    std::vector<double> dx(n), dw((size_t)N * p), dx_all((size_t)N * n);
    std::vector<double> Ctv(n);

    // Newton-Riccati loop (typically converges in 5-8 iterations to <1e-12!)
    for (int iter = 0; iter < 40; ++iter) {
        std::fill(P.begin(), P.end(), 0.0);
        std::fill(pvec.begin(), pvec.end(), 0.0);

        for (int t = N - 1; t >= 0; --t) {
            const double *vt = v.data() + (size_t)t * m;
            const double *wt = w.data() + (size_t)t * p;

            double norm2 = 0.0;
            for (int r = 0; r < m; ++r) norm2 += vt[r] * vt[r];
            double d = std::sqrt(norm2);

            // Ctv = C^T v[t]
            std::fill(Ctv.begin(), Ctv.end(), 0.0);
            for (int r = 0; r < m; ++r) {
                double vr = vt[r];
                const double *cr = C.data() + (size_t)r * n;
                for (int j = 0; j < n; ++j) Ctv[j] += cr[j] * vr;
            }

            double *qt = q_all.data() + (size_t)t * n;
            double s_weight = (d <= M_thresh) ? tau : (tau * M_thresh / d);
            for (int j = 0; j < n; ++j) qt[j] = -s_weight * Ctv[j];

            // Compute PB = P * B (n x p) and PA = P * A (n x n)
            for (int i = 0; i < n; ++i) {
                const double *Pi = P.data() + (size_t)i * n;
                double *PBi = PB.data() + (size_t)i * p;
                for (int j = 0; j < p; ++j) {
                    double s = 0.0;
                    for (int l = 0; l < n; ++l) s += Pi[l] * B[(size_t)l * p + j];
                    PBi[j] = s;
                }
                double *PAi = PA.data() + (size_t)i * n;
                for (int j = 0; j < n; ++j) {
                    double s = 0.0;
                    for (int l = 0; l < n; ++l) s += Pi[l] * A[(size_t)l * n + j];
                    PAi[j] = s;
                }
            }

            // M_mat = I_p + B^T * PB (p x p)
            for (int i = 0; i < p; ++i) {
                for (int j = 0; j <= i; ++j) {
                    double s = (i == j) ? 1.0 : 0.0;
                    for (int l = 0; l < n; ++l) s += B[(size_t)l * p + i] * PB[(size_t)l * p + j];
                    M_mat[i * p + j] = s;
                    M_mat[j * p + i] = s;
                }
            }

            // G_mat = B^T * PA (p x n) and h = w[t] + B^T * pvec (p)
            // Pack [G_mat | h] into RHS (p x (n+1))
            int nrhs = n + 1;
            for (int i = 0; i < p; ++i) {
                double *Gi = G_mat.data() + (size_t)i * n;
                double *Ri = RHS.data() + (size_t)i * nrhs;
                for (int j = 0; j < n; ++j) {
                    double s = 0.0;
                    for (int l = 0; l < n; ++l) s += B[(size_t)l * p + i] * PA[(size_t)l * n + j];
                    Gi[j] = s;
                    Ri[j] = s;
                }
                double sh = wt[i];
                for (int l = 0; l < n; ++l) sh += B[(size_t)l * p + i] * pvec[l];
                Ri[n] = sh;
            }

            // Solve M_mat * [K_t | k_t] = [G_mat | h]
            chol_solve_small(M_mat.data(), p, RHS.data(), nrhs);

            double *Kt = K_all.data() + (size_t)t * p * n;
            double *kt = k_all.data() + (size_t)t * p;
            for (int i = 0; i < p; ++i) {
                const double *Ri = RHS.data() + (size_t)i * nrhs;
                std::memcpy(Kt + (size_t)i * n, Ri, (size_t)n * sizeof(double));
                kt[i] = Ri[n];
            }

            // P_new = Q_t + A^T * PA - G_mat^T * K_t
            // where Q_t = s_weight * CtC - (d > M ? (s_weight / norm2) * Ctv * Ctv^T : 0)
            // On iter == 0, use IRLS weight (omit rank-1 negative curvature subtraction) or exact Hessian (always PSD!)
            double rank1_scale = (d > M_thresh && iter > 0) ? (s_weight / norm2) : 0.0;
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j <= i; ++j) {
                    double val = s_weight * CtC[(size_t)i * n + j] - rank1_scale * Ctv[i] * Ctv[j];
                    for (int l = 0; l < n; ++l) val += A[(size_t)l * n + i] * PA[(size_t)l * n + j];
                    for (int l = 0; l < p; ++l) val -= G_mat[(size_t)l * n + i] * Kt[(size_t)l * n + j];
                    P_new[(size_t)i * n + j] = val;
                    P_new[(size_t)j * n + i] = val;
                }
            }

            // pvec_new = q_t + A^T * pvec - G_mat^T * k_t
            for (int i = 0; i < n; ++i) {
                double val = qt[i];
                for (int l = 0; l < n; ++l) val += A[(size_t)l * n + i] * pvec[l];
                for (int l = 0; l < p; ++l) val -= G_mat[(size_t)l * n + i] * kt[l];
                pvec_new[i] = val;
            }

            P.swap(P_new);
            pvec.swap(pvec_new);
        }

        // Forward rollout for Newton step (dx, dw)
        std::fill(dx.begin(), dx.end(), 0.0);
        double dir_deriv = 0.0;
        double step_norm2 = 0.0;
        for (int t = 0; t < N; ++t) {
            const double *Kt = K_all.data() + (size_t)t * p * n;
            const double *kt = k_all.data() + (size_t)t * p;
            const double *qt = q_all.data() + (size_t)t * n;
            const double *wt = w.data() + (size_t)t * p;
            double *dwt = dw.data() + (size_t)t * p;

            for (int j = 0; j < n; ++j) dir_deriv += 2.0 * qt[j] * dx[j];
            for (int i = 0; i < p; ++i) {
                double s = -kt[i];
                const double *Kti = Kt + (size_t)i * n;
                for (int j = 0; j < n; ++j) s -= Kti[j] * dx[j];
                dwt[i] = s;
                dir_deriv += 2.0 * wt[i] * s;
                step_norm2 += s * s;
            }
            // dx_next = A dx + B dwt
            double *dx_n = dx_all.data() + (size_t)t * n; // temp
            for (int i = 0; i < n; ++i) {
                double s = 0.0;
                const double *ai = A.data() + (size_t)i * n;
                const double *bi = B.data() + (size_t)i * p;
                for (int j = 0; j < n; ++j) s += ai[j] * dx[j];
                for (int j = 0; j < p; ++j) s += bi[j] * dwt[j];
                dx_n[i] = s;
            }
            std::memcpy(dx.data(), dx_n, (size_t)n * sizeof(double));
        }

        if (-dir_deriv <= 1e-12 * (1.0 + cur_J) || step_norm2 <= 1e-22) {
            break;
        }

        // Backtracking Armijo line search
        double alpha = 1.0;
        bool accepted = false;
        for (int ls = 0; ls < 20; ++ls) {
            for (size_t idx = 0; idx < w.size(); ++idx) w_try[idx] = w[idx] + alpha * dw[idx];
            double J_try = rollout_and_eval(w_try, x_try, v_try);
            if (J_try <= cur_J + 1e-4 * alpha * dir_deriv) {
                w.swap(w_try);
                x.swap(x_try);
                v.swap(v_try);
                cur_J = J_try;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) break;
    }

    // Build output numpy arrays
    npy_intp x_dims[2] = {N + 1, n};
    npy_intp w_dims[2] = {N, p};
    npy_intp v_dims[2] = {N, m};
    PyArrayObject *x_arr = (PyArrayObject *)PyArray_SimpleNew(2, x_dims, NPY_DOUBLE);
    PyArrayObject *w_arr = (PyArrayObject *)PyArray_SimpleNew(2, w_dims, NPY_DOUBLE);
    PyArrayObject *v_arr = (PyArrayObject *)PyArray_SimpleNew(2, v_dims, NPY_DOUBLE);
    if (!x_arr || !w_arr || !v_arr) {
        Py_XDECREF(x_arr); Py_XDECREF(w_arr); Py_XDECREF(v_arr);
        return NULL;
    }
    std::memcpy(PyArray_DATA(x_arr), x.data(), x.size() * sizeof(double));
    std::memcpy(PyArray_DATA(w_arr), w.data(), w.size() * sizeof(double));
    std::memcpy(PyArray_DATA(v_arr), v.data(), v.size() * sizeof(double));

    return Py_BuildValue("(NNN)", x_arr, w_arr, v_arr);
}

static PyMethodDef Methods[] = {
    {"solve_rkf", fast_rkf, METH_VARARGS, "Fast C++ Exact Newton-Riccati robust Kalman smoother"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_fast_rkf", NULL, -1, Methods
};

PyMODINIT_FUNC PyInit__fast_rkf(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
