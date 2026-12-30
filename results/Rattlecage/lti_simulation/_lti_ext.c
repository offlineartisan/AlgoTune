#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MAX_M 18

static void mat_mul(int n, const double *A, const double *B, double *C) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double s = 0.0;
            for (int k = 0; k < n; k++) s += A[i * n + k] * B[k * n + j];
            C[i * n + j] = s;
        }
    }
}

/* Solve A * X = B in-place (X overwrites B) via Gaussian elimination with partial pivoting */
static int solve_mat(int n, double *A, double *B) {
    for (int k = 0; k < n; k++) {
        int piv = k;
        double maxv = fabs(A[k * n + k]);
        for (int i = k + 1; i < n; i++) {
            double v = fabs(A[i * n + k]);
            if (v > maxv) { maxv = v; piv = i; }
        }
        if (maxv < 1e-30) return -1;
        if (piv != k) {
            for (int j = k; j < n; j++) {
                double t = A[k * n + j]; A[k * n + j] = A[piv * n + j]; A[piv * n + j] = t;
            }
            for (int j = 0; j < n; j++) {
                double t = B[k * n + j]; B[k * n + j] = B[piv * n + j]; B[piv * n + j] = t;
            }
        }
        double inv = 1.0 / A[k * n + k];
        for (int i = k + 1; i < n; i++) {
            double f = A[i * n + k] * inv;
            A[i * n + k] = 0.0;
            for (int j = k + 1; j < n; j++) A[i * n + j] -= f * A[k * n + j];
            for (int j = 0; j < n; j++) B[i * n + j] -= f * B[k * n + j];
        }
    }
    for (int i = n - 1; i >= 0; i--) {
        double inv = 1.0 / A[i * n + i];
        for (int j = 0; j < n; j++) {
            double s = B[i * n + j];
            for (int k = i + 1; k < n; k++) s -= A[i * n + k] * B[k * n + j];
            B[i * n + j] = s * inv;
        }
    }
    return 0;
}

/* Scaling and squaring Padé [13/13] matrix exponential for small n <= MAX_M */
static int expm_small(int n, const double *A_in, double *E) {
    static const double b[14] = {
        64764752532480000.0, 32382376266240000.0, 7771770303897600.0,
        1187353796428800.0,  129060195264000.0,   10559470521600.0,
        670442572800.0,      33522128640.0,       1323241920.0,
        40840800.0,          960960.0,            16380.0,
        182.0,               1.0
    };

    /* 1-norm of A_in */
    double norm1 = 0.0;
    for (int j = 0; j < n; j++) {
        double col = 0.0;
        for (int i = 0; i < n; i++) col += fabs(A_in[i * n + j]);
        if (col > norm1) norm1 = col;
    }

    int s = 0;
    double theta13 = 5.371920351148152;
    if (norm1 > theta13) {
        s = (int)ceil(log2(norm1 / theta13));
        if (s < 0) s = 0;
    }
    double scale = ldexp(1.0, -s);

    double A[MAX_M * MAX_M], A2[MAX_M * MAX_M], A4[MAX_M * MAX_M], A6[MAX_M * MAX_M];
    double U[MAX_M * MAX_M], V[MAX_M * MAX_M], T1[MAX_M * MAX_M], T2[MAX_M * MAX_M];

    for (int i = 0; i < n * n; i++) A[i] = A_in[i] * scale;
    mat_mul(n, A, A, A2);
    mat_mul(n, A2, A2, A4);
    mat_mul(n, A2, A4, A6);

    /* T1 = b13*A6 + b11*A4 + b9*A2 */
    for (int i = 0; i < n * n; i++) {
        T1[i] = b[13] * A6[i] + b[11] * A4[i] + b[9] * A2[i];
    }
    mat_mul(n, A6, T1, T2);
    for (int i = 0; i < n * n; i++) {
        T2[i] += b[7] * A6[i] + b[5] * A4[i] + b[3] * A2[i];
    }
    for (int i = 0; i < n; i++) T2[i * n + i] += b[1];
    mat_mul(n, A, T2, U);

    /* V = A6*(b12*A6 + b10*A4 + b8*A2) + b6*A6 + b4*A4 + b2*A2 + b0*I */
    for (int i = 0; i < n * n; i++) {
        T1[i] = b[12] * A6[i] + b[10] * A4[i] + b[8] * A2[i];
    }
    mat_mul(n, A6, T1, V);
    for (int i = 0; i < n * n; i++) {
        V[i] += b[6] * A6[i] + b[4] * A4[i] + b[2] * A2[i];
    }
    for (int i = 0; i < n; i++) V[i * n + i] += b[0];

    /* (V - U) * R = (V + U) */
    for (int i = 0; i < n * n; i++) {
        T1[i] = V[i] - U[i];
        E[i] = V[i] + U[i];
    }
    if (solve_mat(n, T1, E) < 0) return -1;

    for (int k = 0; k < s; k++) {
        mat_mul(n, E, E, T1);
        memcpy(E, T1, (size_t)(n * n) * sizeof(double));
    }
    return 0;
}

static PyObject *fast_lsim(PyObject *self, PyObject *args) {
    PyObject *num_obj, *den_obj, *u_obj, *t_obj;
    if (!PyArg_ParseTuple(args, "OOOO", &num_obj, &den_obj, &u_obj, &t_obj)) return NULL;

    PyArrayObject *num_arr = (PyArrayObject *)PyArray_FROM_OTF(num_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    PyArrayObject *den_arr = (PyArrayObject *)PyArray_FROM_OTF(den_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    PyArrayObject *u_arr = (PyArrayObject *)PyArray_FROM_OTF(u_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    PyArrayObject *t_arr = (PyArrayObject *)PyArray_FROM_OTF(t_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    if (!num_arr || !den_arr || !u_arr || !t_arr) {
        Py_XDECREF(num_arr); Py_XDECREF(den_arr); Py_XDECREF(u_arr); Py_XDECREF(t_arr);
        return NULL;
    }

    Py_ssize_t n_num = PyArray_SIZE(num_arr);
    Py_ssize_t n_den = PyArray_SIZE(den_arr);
    Py_ssize_t n_u = PyArray_SIZE(u_arr);
    Py_ssize_t n_t = PyArray_SIZE(t_arr);

    const double *num_raw = (const double *)PyArray_DATA(num_arr);
    const double *den_raw = (const double *)PyArray_DATA(den_arr);
    const double *u = (const double *)PyArray_DATA(u_arr);
    const double *t = (const double *)PyArray_DATA(t_arr);

    /* Strip leading zeros from den and num (matching scipy.signal.normalize) */
    Py_ssize_t d0 = 0;
    while (d0 < n_den && den_raw[d0] == 0.0) d0++;
    Py_ssize_t a_len = n_den - d0;
    Py_ssize_t p = a_len - 1; /* state dimension */

    Py_ssize_t num0 = 0;
    while (num0 < n_num - 1 && num_raw[num0] == 0.0) num0++;
    Py_ssize_t b_len = n_num - num0;

    if (a_len <= 0 || b_len > a_len || p > MAX_M - 2 || n_t != n_u || n_t < 2) {
        Py_DECREF(num_arr); Py_DECREF(den_arr); Py_DECREF(u_arr); Py_DECREF(t_arr);
        Py_RETURN_NONE;
    }

    /* Check uniform spacing of t */
    double dt = t[1] - t[0];
    double tol = 1e-8 + 1e-5 * fabs(dt);
    for (Py_ssize_t i = 2; i < n_t; i++) {
        if (fabs((t[i] - t[i - 1]) - dt) > tol) {
            Py_DECREF(num_arr); Py_DECREF(den_arr); Py_DECREF(u_arr); Py_DECREF(t_arr);
            Py_RETURN_NONE;
        }
    }

    /* Normalize den[0] = 1 and pad num to length a_len */
    double den_norm[MAX_M], num_pad[MAX_M];
    double inv_d0 = 1.0 / den_raw[d0];
    for (Py_ssize_t i = 0; i < a_len; i++) {
        den_norm[i] = den_raw[d0 + i] * inv_d0;
        num_pad[i] = 0.0;
    }
    Py_ssize_t pad = a_len - b_len;
    for (Py_ssize_t i = 0; i < b_len; i++) {
        num_pad[pad + i] = num_raw[num0 + i] * inv_d0;
    }

    double D_val = num_pad[0];

    if (p == 0) {
        PyObject *out = PyList_New(n_t);
        if (out) {
            for (Py_ssize_t k = 0; k < n_t; k++) {
                PyList_SET_ITEM(out, k, PyFloat_FromDouble(D_val * u[k]));
            }
        }
        Py_DECREF(num_arr); Py_DECREF(den_arr); Py_DECREF(u_arr); Py_DECREF(t_arr);
        return out;
    }

    /* Controllable canonical form (matches scipy.signal.tf2ss):
     * A[0, j] = -den_norm[j+1]
     * A[i, i-1] = 1 for i >= 1
     * B[0] = 1, B[1..] = 0
     * C[j] = num_pad[j+1] - num_pad[0] * den_norm[j+1]
     */
    int m = (int)(p + 2);
    double MT[MAX_M * MAX_M];
    memset(MT, 0, sizeof(MT));

    /* Build M first, then transpose into MT:
     * M = [ A*dt   B*dt   0 ]
     *     [  0      0     1 ]
     *     [  0      0     0 ]
     * So MT[j, i] = M[i, j]:
     * A[0, j]*dt -> MT[j, 0] = -den_norm[j+1]*dt
     * A[i, i-1]*dt -> MT[i-1, i] = dt
     * B[0]*dt -> MT[p, 0] = dt
     * M[p, p+1] = 1 -> MT[p+1, p] = 1.0
     */
    for (int j = 0; j < p; j++) {
        MT[j * m + 0] = -den_norm[j + 1] * dt;
    }
    for (int i = 1; i < p; i++) {
        MT[(i - 1) * m + i] = dt;
    }
    MT[p * m + 0] = dt;
    MT[(p + 1) * m + p] = 1.0;

    double expMT[MAX_M * MAX_M];
    if (expm_small(m, MT, expMT) < 0) {
        Py_DECREF(num_arr); Py_DECREF(den_arr); Py_DECREF(u_arr); Py_DECREF(t_arr);
        Py_RETURN_NONE;
    }

    double C[MAX_M];
    for (int j = 0; j < p; j++) {
        C[j] = num_pad[j + 1] - D_val * den_norm[j + 1];
    }

    PyObject *out = PyList_New(n_t);
    if (!out) {
        Py_DECREF(num_arr); Py_DECREF(den_arr); Py_DECREF(u_arr); Py_DECREF(t_arr);
        return NULL;
    }

    if (p == 2) {
        /* Specialized register-only 2nd-order loop (expMT is 4x4)
         * xout[i] = xout[i-1] @ Ad + u[i-1] * Bd0 + u[i] * Bd1
         * Ad[r, c] = expMT[r*4 + c]
         * Bd1[c] = expMT[3*4 + c]
         * Bd0[c] = expMT[2*4 + c] - Bd1[c]
         */
        double a00 = expMT[0], a01 = expMT[1];
        double a10 = expMT[4], a11 = expMT[5];
        double b10 = expMT[12], b11 = expMT[13];
        double b00 = expMT[8] - b10, b01 = expMT[9] - b11;
        double c0 = C[0], c1 = C[1];

        double x0 = 0.0, x1 = 0.0;
        double u_prev = u[0];
        PyList_SET_ITEM(out, 0, PyFloat_FromDouble(D_val * u_prev));
        for (Py_ssize_t k = 1; k < n_t; k++) {
            double u_cur = u[k];
            double nx0 = x0 * a00 + x1 * a10 + u_prev * b00 + u_cur * b10;
            double nx1 = x0 * a01 + x1 * a11 + u_prev * b01 + u_cur * b11;
            x0 = nx0;
            x1 = nx1;
            u_prev = u_cur;
            double y = x0 * c0 + x1 * c1 + D_val * u_cur;
            PyList_SET_ITEM(out, k, PyFloat_FromDouble(y));
        }
    } else {
        double Ad[MAX_M * MAX_M], Bd0[MAX_M], Bd1[MAX_M];
        for (int r = 0; r < p; r++) {
            for (int c = 0; c < p; c++) {
                Ad[r * p + c] = expMT[r * m + c];
            }
            Bd1[r] = expMT[(p + 1) * m + r];
            Bd0[r] = expMT[p * m + r] - Bd1[r];
        }
        double x[MAX_M], nx[MAX_M];
        memset(x, 0, sizeof(x));
        double u_prev = u[0];
        PyList_SET_ITEM(out, 0, PyFloat_FromDouble(D_val * u_prev));
        for (Py_ssize_t k = 1; k < n_t; k++) {
            double u_cur = u[k];
            for (int c = 0; c < p; c++) {
                double s = u_prev * Bd0[c] + u_cur * Bd1[c];
                for (int r = 0; r < p; r++) s += x[r] * Ad[r * p + c];
                nx[c] = s;
            }
            double y = D_val * u_cur;
            for (int c = 0; c < p; c++) {
                x[c] = nx[c];
                y += x[c] * C[c];
            }
            u_prev = u_cur;
            PyList_SET_ITEM(out, k, PyFloat_FromDouble(y));
        }
    }

    Py_DECREF(num_arr); Py_DECREF(den_arr); Py_DECREF(u_arr); Py_DECREF(t_arr);
    return out;
}

static PyMethodDef methods[] = {
    {"fast_lsim", fast_lsim, METH_VARARGS, "Fast continuous-time LTI simulation"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_lti_ext",
    NULL,
    -1,
    methods
};

PyMODINIT_FUNC PyInit__lti_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
