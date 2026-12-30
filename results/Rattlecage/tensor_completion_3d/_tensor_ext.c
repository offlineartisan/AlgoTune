#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* Cyclic Jacobi symmetric eigensolver for small d x d matrix G (overwritten with eigenvalues on diag),
 * eigenvectors stored as columns of V (d x d). */
static void jacobi_sym_eig(int d, double *G, double *V) {
    memset(V, 0, (size_t)(d * d) * sizeof(double));
    for (int i = 0; i < d; i++) V[i * d + i] = 1.0;

    for (int sweep = 0; sweep < 30; sweep++) {
        double off = 0.0;
        for (int p = 0; p < d; p++) {
            for (int q = p + 1; q < d; q++) {
                off += fabs(G[p * d + q]);
            }
        }
        if (off < 1e-14) break;

        for (int p = 0; p < d; p++) {
            for (int q = p + 1; q < d; q++) {
                double gpq = G[p * d + q];
                if (fabs(gpq) < 1e-16) continue;
                double gpp = G[p * d + p];
                double gqq = G[q * d + q];
                double tau = (gqq - gpp) / (2.0 * gpq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;

                G[p * d + p] = gpp - t * gpq;
                G[q * d + q] = gqq + t * gpq;
                G[p * d + q] = 0.0;
                G[q * d + p] = 0.0;

                for (int r = 0; r < d; r++) {
                    if (r == p || r == q) continue;
                    double grp = G[r * d + p];
                    double grq = G[r * d + q];
                    double nrp = c * grp - s * grq;
                    double nrq = s * grp + c * grq;
                    G[r * d + p] = nrp; G[p * d + r] = nrp;
                    G[r * d + q] = nrq; G[q * d + r] = nrq;
                }
                for (int r = 0; r < d; r++) {
                    double vrp = V[r * d + p];
                    double vrq = V[r * d + q];
                    V[r * d + p] = c * vrp - s * vrq;
                    V[r * d + q] = s * vrp + c * vrq;
                }
            }
        }
    }
}

/* Singular Value Thresholding of d x cols matrix A (with d <= cols) via d x d Gram matrix A A^T.
 * Writes result into out (d x cols). */
static void svt_tall_or_wide(int d, int cols, const double *A, double tau, double *out,
                             double *G, double *V, double *S) {
    /* G = A * A^T (d x d) */
    for (int i = 0; i < d; i++) {
        const double *Ai = A + i * cols;
        for (int j = 0; j <= i; j++) {
            const double *Aj = A + j * cols;
            double sum = 0.0;
            for (int c = 0; c < cols; c++) sum += Ai[c] * Aj[c];
            G[i * d + j] = sum;
            G[j * d + i] = sum;
        }
    }

    jacobi_sym_eig(d, G, V);

    /* S = V * diag(shrink) * V^T */
    double shrink[64];
    double *sh = (d <= 64) ? shrink : (double *)malloc((size_t)d * sizeof(double));
    for (int r = 0; r < d; r++) {
        double lam = G[r * d + r];
        if (lam > 0.0) {
            double sig = sqrt(lam);
            sh[r] = (sig > tau) ? (1.0 - tau / sig) : 0.0;
        } else {
            sh[r] = 0.0;
        }
    }

    for (int i = 0; i < d; i++) {
        for (int j = 0; j <= i; j++) {
            double sum = 0.0;
            for (int r = 0; r < d; r++) {
                sum += V[i * d + r] * sh[r] * V[j * d + r];
            }
            S[i * d + j] = sum;
            S[j * d + i] = sum;
        }
    }
    if (d > 64) free(sh);

    /* out = S * A */
    for (int i = 0; i < d; i++) {
        double *oi = out + i * cols;
        const double *Si = S + i * d;
        for (int c = 0; c < cols; c++) oi[c] = 0.0;
        for (int k = 0; k < d; k++) {
            double sik = Si[k];
            if (sik == 0.0) continue;
            const double *Ak = A + k * cols;
            for (int c = 0; c < cols; c++) oi[c] += sik * Ak[c];
        }
    }
}

/* HaLRTC ADMM for 3D tensor completion:
 * min_X sum_{k=1}^3 ||X_(k)||_*  s.t. X[mask] == obs[mask] */
static PyObject *solve_halrtc(PyObject *self, PyObject *args) {
    PyObject *tensor_obj, *mask_obj;
    if (!PyArg_ParseTuple(args, "OO", &tensor_obj, &mask_obj)) return NULL;

    PyArrayObject *T_arr = (PyArrayObject *)PyArray_FROM_OTF(tensor_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    PyArrayObject *M_arr = (PyArrayObject *)PyArray_FROM_OTF(mask_obj, NPY_BOOL, NPY_ARRAY_C_CONTIGUOUS);
    if (!T_arr || !M_arr) {
        Py_XDECREF(T_arr); Py_XDECREF(M_arr);
        return NULL;
    }

    if (PyArray_NDIM(T_arr) != 3 || PyArray_NDIM(M_arr) != 3) {
        Py_DECREF(T_arr); Py_DECREF(M_arr);
        Py_RETURN_NONE;
    }

    int d1 = (int)PyArray_DIM(T_arr, 0);
    int d2 = (int)PyArray_DIM(T_arr, 1);
    int d3 = (int)PyArray_DIM(T_arr, 2);
    int N = d1 * d2 * d3;
    int dmax = d1 > d2 ? (d1 > d3 ? d1 : d3) : (d2 > d3 ? d2 : d3);

    const double *obs = (const double *)PyArray_DATA(T_arr);
    const unsigned char *mask = (const unsigned char *)PyArray_DATA(M_arr);

    npy_intp dims[3] = {d1, d2, d3};
    PyObject *out_arr = PyArray_SimpleNew(3, dims, NPY_DOUBLE);
    if (!out_arr) {
        Py_DECREF(T_arr); Py_DECREF(M_arr);
        return NULL;
    }
    double *X = (double *)PyArray_DATA((PyArrayObject *)out_arr);

    /* Initialize X with observed entries (unobserved = 0) and compute scale */
    double obs_norm2 = 0.0;
    int n_obs = 0;
    for (int idx = 0; idx < N; idx++) {
        if (mask[idx]) {
            X[idx] = obs[idx];
            obs_norm2 += obs[idx] * obs[idx];
            n_obs++;
        } else {
            X[idx] = 0.0;
        }
    }

    if (n_obs == 0 || n_obs == N) {
        Py_DECREF(T_arr); Py_DECREF(M_arr);
        return out_arr;
    }

    double *M0 = (double *)calloc((size_t)N, sizeof(double));
    double *M1 = (double *)calloc((size_t)N, sizeof(double));
    double *M2 = (double *)calloc((size_t)N, sizeof(double));
    double *Y0 = (double *)calloc((size_t)N, sizeof(double));
    double *Y1 = (double *)calloc((size_t)N, sizeof(double));
    double *Y2 = (double *)calloc((size_t)N, sizeof(double));
    double *U_buf = (double *)malloc((size_t)N * sizeof(double));
    double *U_out = (double *)malloc((size_t)N * sizeof(double));
    double *G = (double *)malloc((size_t)(dmax * dmax) * sizeof(double));
    double *V = (double *)malloc((size_t)(dmax * dmax) * sizeof(double));
    double *S = (double *)malloc((size_t)(dmax * dmax) * sizeof(double));

    if (!M0 || !M1 || !M2 || !Y0 || !Y1 || !Y2 || !U_buf || !U_out || !G || !V || !S) {
        free(M0); free(M1); free(M2); free(Y0); free(Y1); free(Y2);
        free(U_buf); free(U_out); free(G); free(V); free(S);
        Py_DECREF(T_arr); Py_DECREF(M_arr); Py_DECREF(out_arr);
        return PyErr_NoMemory();
    }

    double scale = sqrt(obs_norm2 / (double)n_obs);
    if (scale < 1e-6) scale = 1.0;
    double rho = 0.05 / scale;
    double rho_max = 100.0 / scale;

    int d23 = d2 * d3;
    int d13 = d1 * d3;
    int d12 = d1 * d2;

    for (int iter = 0; iter < 150; iter++) {
        double inv_rho = 1.0 / rho;
        double tau = inv_rho; /* weight alpha_k = 1.0 for each mode */

        /* Mode 1: shape (d1, d2*d3) - already contiguous! */
        for (int idx = 0; idx < N; idx++) U_buf[idx] = X[idx] + Y0[idx] * inv_rho;
        svt_tall_or_wide(d1, d23, U_buf, tau, M0, G, V, S);

        /* Mode 2: shape (d2, d1*d3), unfolding2[j, i*d3 + k] = T[i, j, k] */
        for (int i = 0; i < d1; i++) {
            for (int j = 0; j < d2; j++) {
                int src_base = (i * d2 + j) * d3;
                int dst_base = j * d13 + i * d3;
                for (int k = 0; k < d3; k++) {
                    int idx = src_base + k;
                    U_buf[dst_base + k] = X[idx] + Y1[idx] * inv_rho;
                }
            }
        }
        svt_tall_or_wide(d2, d13, U_buf, tau, U_out, G, V, S);
        for (int i = 0; i < d1; i++) {
            for (int j = 0; j < d2; j++) {
                int dst_base = (i * d2 + j) * d3;
                int src_base = j * d13 + i * d3;
                for (int k = 0; k < d3; k++) {
                    M1[dst_base + k] = U_out[src_base + k];
                }
            }
        }

        /* Mode 3: shape (d3, d1*d2), unfolding3[k, i*d2 + j] = T[i, j, k] */
        for (int i = 0; i < d1; i++) {
            for (int j = 0; j < d2; j++) {
                int src_base = (i * d2 + j) * d3;
                int col = i * d2 + j;
                for (int k = 0; k < d3; k++) {
                    int idx = src_base + k;
                    U_buf[k * d12 + col] = X[idx] + Y2[idx] * inv_rho;
                }
            }
        }
        svt_tall_or_wide(d3, d12, U_buf, tau, U_out, G, V, S);
        for (int i = 0; i < d1; i++) {
            for (int j = 0; j < d2; j++) {
                int dst_base = (i * d2 + j) * d3;
                int col = i * d2 + j;
                for (int k = 0; k < d3; k++) {
                    M2[dst_base + k] = U_out[k * d12 + col];
                }
            }
        }

        /* Update X and duals Y0, Y1, Y2 */
        double prim_err2 = 0.0;
        double x_norm2 = 0.0;
        for (int idx = 0; idx < N; idx++) {
            double xnew;
            if (mask[idx]) {
                xnew = obs[idx];
            } else {
                xnew = (M0[idx] + M1[idx] + M2[idx] - (Y0[idx] + Y1[idx] + Y2[idx]) * inv_rho) / 3.0;
            }
            X[idx] = xnew;
            x_norm2 += xnew * xnew;
            double r0 = xnew - M0[idx];
            double r1 = xnew - M1[idx];
            double r2 = xnew - M2[idx];
            Y0[idx] += rho * r0;
            Y1[idx] += rho * r1;
            Y2[idx] += rho * r2;
            prim_err2 += r0 * r0 + r1 * r1 + r2 * r2;
        }

        if (iter >= 20 && prim_err2 < 1e-9 * (x_norm2 + 1e-12)) {
            break;
        }
        if (rho < rho_max) {
            rho *= 1.08;
            if (rho > rho_max) rho = rho_max;
        }
    }

    free(M0); free(M1); free(M2); free(Y0); free(Y1); free(Y2);
    free(U_buf); free(U_out); free(G); free(V); free(S);
    Py_DECREF(T_arr); Py_DECREF(M_arr);
    return out_arr;
}

static PyMethodDef methods[] = {
    {"solve_halrtc", solve_halrtc, METH_VARARGS, "Fast C HaLRTC ADMM for 3D tensor completion"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_tensor_ext",
    NULL,
    -1,
    methods
};

PyMODINIT_FUNC PyInit__tensor_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
