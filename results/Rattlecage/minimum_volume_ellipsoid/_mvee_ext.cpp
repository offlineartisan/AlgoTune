#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstring>

extern "C" {
void dpotrf_(const char* uplo, const int* n, double* a, const int* lda, int* info);
void dpotri_(const char* uplo, const int* n, double* a, const int* lda, int* info);
void dsyevd_(const char* jobz, const char* uplo, const int* n, double* a, const int* lda,
             double* w, double* work, const int* lwork, int* iwork, const int* liwork, int* info);
}

// Compute H = (sum_i u_i q_i q_i^T)^{-1} for q_i in R^m (m = d+1)
static bool recompute_H(int n, int m, const double* Q, const double* u, double* H) {
    std::memset(H, 0, sizeof(double) * m * m);
    for (int i = 0; i < n; ++i) {
        double ui = u[i];
        if (ui <= 0.0) continue;
        const double* qi = Q + (size_t)i * m;
        for (int r = 0; r < m; ++r) {
            double ur = ui * qi[r];
            double* Hr = H + (size_t)r * m;
            for (int c = 0; c <= r; ++c) {
                Hr[c] += ur * qi[c];
            }
        }
    }
    // Note: Fortran sees row-major lower triangle as upper triangle ('U')
    char uplo = 'U';
    int info = 0;
    dpotrf_(&uplo, &m, H, &m, &info);
    if (info != 0) return false;
    dpotri_(&uplo, &m, H, &m, &info);
    if (info != 0) return false;
    // Symmetrize
    for (int r = 0; r < m; ++r) {
        for (int c = r + 1; c < m; ++c) {
            H[(size_t)r * m + c] = H[(size_t)c * m + r];
        }
    }
    return true;
}

static PyObject* solve_mvee(PyObject* self, PyObject* args) {
    PyObject* pts_obj;
    if (!PyArg_ParseTuple(args, "O", &pts_obj)) return nullptr;

    PyArrayObject* pts_arr = (PyArrayObject*)PyArray_FROM_OTF(pts_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    if (!pts_arr) return nullptr;
    if (PyArray_NDIM(pts_arr) != 2) {
        Py_DECREF(pts_arr);
        Py_RETURN_NONE;
    }
    int n = (int)PyArray_DIM(pts_arr, 0);
    int d = (int)PyArray_DIM(pts_arr, 1);
    if (n <= d || d < 1) {
        Py_DECREF(pts_arr);
        Py_RETURN_NONE;
    }
    const double* A = (const double*)PyArray_DATA(pts_arr);

    int m = d + 1;
    std::vector<double> Q((size_t)n * m);
    for (int i = 0; i < n; ++i) {
        std::memcpy(&Q[(size_t)i * m], &A[(size_t)i * d], sizeof(double) * d);
        Q[(size_t)i * m + d] = 1.0;
    }

    // Initialize weights u uniformly (or KY init when n > 4*m)
    std::vector<double> u(n, 0.0);
    if (n <= 4 * m) {
        double inv_n = 1.0 / (double)n;
        std::fill(u.begin(), u.end(), inv_n);
    } else {
        // Kumar-Yildirim initialization: pick extreme points along random/coordinate dirs
        std::vector<int> chosen;
        chosen.reserve(2 * m);
        std::vector<uint8_t> mark(n, 0);
        for (int k = 0; k < d; ++k) {
            int imin = 0, imax = 0;
            double vmin = A[k], vmax = A[k];
            for (int i = 1; i < n; ++i) {
                double v = A[(size_t)i * d + k];
                if (v < vmin) { vmin = v; imin = i; }
                if (v > vmax) { vmax = v; imax = i; }
            }
            if (!mark[imin]) { mark[imin] = 1; chosen.push_back(imin); }
            if (!mark[imax]) { mark[imax] = 1; chosen.push_back(imax); }
        }
        double inv_c = 1.0 / (double)chosen.size();
        for (int idx : chosen) u[idx] = inv_c;
    }

    std::vector<double> H((size_t)m * m);
    if (!recompute_H(n, m, Q.data(), u.data(), H.data())) {
        // Retry with uniform weights
        double inv_n = 1.0 / (double)n;
        std::fill(u.begin(), u.end(), inv_n);
        if (!recompute_H(n, m, Q.data(), u.data(), H.data())) {
            Py_DECREF(pts_arr);
            Py_RETURN_NONE;
        }
    }

    std::vector<double> g(n);
    std::vector<double> v(m);
    auto recompute_g = [&]() {
        for (int i = 0; i < n; ++i) {
            const double* qi = &Q[(size_t)i * m];
            double s = 0.0;
            for (int r = 0; r < m; ++r) {
                const double* Hr = &H[(size_t)r * m];
                double acc = 0.0;
                for (int c = 0; c < m; ++c) acc += Hr[c] * qi[c];
                s += qi[r] * acc;
            }
            g[i] = s;
        }
    };
    recompute_g();

    const double dm = (double)m;
    const double tol = 1e-5;
    const int max_iter = 20000;

    for (int iter = 0; iter < max_iter; ++iter) {
        int j_max = 0;
        double g_max = g[0];
        int j_min = -1;
        double g_min = 1e300;
        for (int i = 0; i < n; ++i) {
            double gi = g[i];
            if (gi > g_max) { g_max = gi; j_max = i; }
            if (u[i] > 1e-15 && gi < g_min) { g_min = gi; j_min = i; }
        }

        double eps_plus = g_max / dm - 1.0;
        double eps_minus = (j_min >= 0) ? (1.0 - g_min / dm) : 0.0;
        if (eps_plus <= tol && eps_minus <= tol) {
            break;
        }

        int idx;
        double alpha;
        double gj;
        bool is_drop = false;

        if (eps_plus >= eps_minus || j_min < 0) {
            idx = j_max;
            gj = g_max;
            alpha = (gj - dm) / (dm * (gj - 1.0));
        } else {
            idx = j_min;
            gj = g_min;
            is_drop = true;
            double max_drop = u[idx] / (1.0 - u[idx]);
            double step_opt = (gj > 1.0 + 1e-12) ? ((dm - gj) / (dm * (gj - 1.0))) : max_drop;
            double step = std::min(max_drop, step_opt);
            alpha = -step;
        }

        double one_minus_a = 1.0 - alpha;
        double denom = one_minus_a + alpha * gj;
        if (denom <= 1e-12 || one_minus_a <= 1e-12) {
            // Recompute fresh and do safe add step
            if (!recompute_H(n, m, Q.data(), u.data(), H.data())) break;
            recompute_g();
            continue;
        }

        // Update u
        for (int i = 0; i < n; ++i) u[i] *= one_minus_a;
        u[idx] += alpha;
        if (is_drop && u[idx] < 1e-14) u[idx] = 0.0;

        // Compute v = H * q_idx
        const double* qj = &Q[(size_t)idx * m];
        for (int r = 0; r < m; ++r) {
            const double* Hr = &H[(size_t)r * m];
            double acc = 0.0;
            for (int c = 0; c < m; ++c) acc += Hr[c] * qj[c];
            v[r] = acc;
        }

        double inv_oma = 1.0 / one_minus_a;
        double coeff = alpha / denom;

        // Rank-1 update H = inv_oma * (H - coeff * v * v^T)
        for (int r = 0; r < m; ++r) {
            double* Hr = &H[(size_t)r * m];
            double vr = coeff * v[r];
            for (int c = 0; c < m; ++c) {
                Hr[c] = (Hr[c] - vr * v[c]) * inv_oma;
            }
        }

        // Update g_i = inv_oma * (g_i - coeff * (q_i^T v)^2)
        for (int i = 0; i < n; ++i) {
            const double* qi = &Q[(size_t)i * m];
            double w = 0.0;
            for (int r = 0; r < m; ++r) w += qi[r] * v[r];
            g[i] = (g[i] - coeff * w * w) * inv_oma;
        }

        if ((iter & 255) == 255) {
            // Periodic refresh to prevent numerical drift
            double sum_u = 0.0;
            for (int i = 0; i < n; ++i) sum_u += u[i];
            double inv_s = 1.0 / sum_u;
            for (int i = 0; i < n; ++i) u[i] *= inv_s;
            if (!recompute_H(n, m, Q.data(), u.data(), H.data())) break;
            recompute_g();
        }
    }

    // Normalize u
    double sum_u = 0.0;
    for (int i = 0; i < n; ++i) sum_u += u[i];
    if (sum_u <= 0.0) { Py_DECREF(pts_arr); Py_RETURN_NONE; }
    for (int i = 0; i < n; ++i) u[i] /= sum_u;

    // Compute center c = sum u_i a_i
    std::vector<double> center(d, 0.0);
    for (int i = 0; i < n; ++i) {
        double ui = u[i];
        if (ui <= 0.0) continue;
        const double* ai = &A[(size_t)i * d];
        for (int k = 0; k < d; ++k) center[k] += ui * ai[k];
    }

    // Compute covariance S = sum u_i (a_i - c)(a_i - c)^T
    std::vector<double> S((size_t)d * d, 0.0);
    std::vector<double> diff(d);
    for (int i = 0; i < n; ++i) {
        double ui = u[i];
        if (ui <= 0.0) continue;
        const double* ai = &A[(size_t)i * d];
        for (int k = 0; k < d; ++k) diff[k] = ai[k] - center[k];
        for (int r = 0; r < d; ++r) {
            double ur = ui * diff[r];
            double* Sr = &S[(size_t)r * d];
            for (int c = 0; c <= r; ++c) Sr[c] += ur * diff[c];
        }
    }
    for (int r = 0; r < d; ++r) {
        for (int c = r + 1; c < d; ++c) S[(size_t)r * d + c] = S[(size_t)c * d + r];
    }

    // Eigendecompose S via dsyevd_
    std::vector<double> evals(d);
    char jobz = 'V', uplo = 'U';
    int info = 0;
    int lwork = -1, liwork = -1;
    double wkopt = 0.0;
    int iwkopt = 0;
    dsyevd_(&jobz, &uplo, &d, S.data(), &d, evals.data(), &wkopt, &lwork, &iwkopt, &liwork, &info);
    lwork = (int)wkopt + 1;
    liwork = iwkopt + 1;
    std::vector<double> work(lwork);
    std::vector<int> iwork(liwork);
    dsyevd_(&jobz, &uplo, &d, S.data(), &d, evals.data(), work.data(), &lwork, iwork.data(), &liwork, &info);
    if (info != 0 || evals[0] <= 1e-15) {
        Py_DECREF(pts_arr);
        Py_RETURN_NONE;
    }

    // S is column-major eigenvectors: row k of S in C memory is eigenvector k!
    // X = sum_k (1 / sqrt(d * evals[k])) * evec_k * evec_k^T
    npy_intp dims_X[2] = {d, d};
    npy_intp dims_Y[1] = {d};
    PyArrayObject* X_arr = (PyArrayObject*)PyArray_SimpleNew(2, dims_X, NPY_DOUBLE);
    PyArrayObject* Y_arr = (PyArrayObject*)PyArray_SimpleNew(1, dims_Y, NPY_DOUBLE);
    double* X = (double*)PyArray_DATA(X_arr);
    double* Y = (double*)PyArray_DATA(Y_arr);
    std::memset(X, 0, sizeof(double) * d * d);

    std::vector<double> inv_sqrt(d);
    for (int k = 0; k < d; ++k) {
        inv_sqrt[k] = 1.0 / std::sqrt((double)d * evals[k]);
    }
    for (int k = 0; k < d; ++k) {
        const double* ek = &S[(size_t)k * d];
        double w = inv_sqrt[k];
        for (int r = 0; r < d; ++r) {
            double wr = w * ek[r];
            double* Xr = &X[(size_t)r * d];
            for (int c = 0; c <= r; ++c) Xr[c] += wr * ek[c];
        }
    }
    for (int r = 0; r < d; ++r) {
        for (int c = r + 1; c < d; ++c) X[(size_t)r * d + c] = X[(size_t)c * d + r];
    }

    // Y = -X * center
    for (int r = 0; r < d; ++r) {
        const double* Xr = &X[(size_t)r * d];
        double s = 0.0;
        for (int c = 0; c < d; ++c) s += Xr[c] * center[c];
        Y[r] = -s;
    }

    // Ensure strict feasibility: r_max = max_i ||X a_i + Y||_2
    double r_max_sq = 0.0;
    for (int i = 0; i < n; ++i) {
        const double* ai = &A[(size_t)i * d];
        double nsq = 0.0;
        for (int r = 0; r < d; ++r) {
            const double* Xr = &X[(size_t)r * d];
            double s = Y[r];
            for (int c = 0; c < d; ++c) s += Xr[c] * ai[c];
            nsq += s * s;
        }
        if (nsq > r_max_sq) r_max_sq = nsq;
    }
    double r_max = std::sqrt(r_max_sq);
    double scale = 1.0;
    if (r_max > 1.0) {
        scale = 1.0 / (r_max * (1.0 + 1e-12));
        for (int k = 0; k < d * d; ++k) X[k] *= scale;
        for (int k = 0; k < d; ++k) Y[k] *= scale;
    }

    // objective_value = -log(det(X)) = -sum_k log(inv_sqrt[k] * scale)
    double obj = 0.0;
    for (int k = 0; k < d; ++k) {
        obj -= std::log(inv_sqrt[k] * scale);
    }

    Py_DECREF(pts_arr);

    PyObject* ell = PyDict_New();
    PyDict_SetItemString(ell, "X", (PyObject*)X_arr);
    PyDict_SetItemString(ell, "Y", (PyObject*)Y_arr);
    Py_DECREF(X_arr);
    Py_DECREF(Y_arr);

    PyObject* res = PyDict_New();
    PyObject* obj_py = PyFloat_FromDouble(obj);
    PyDict_SetItemString(res, "objective_value", obj_py);
    PyDict_SetItemString(res, "ellipsoid", ell);
    Py_DECREF(obj_py);
    Py_DECREF(ell);
    return res;
}

static PyMethodDef methods[] = {
    {"solve_mvee", solve_mvee, METH_VARARGS, "Solve MVEE via Todd-Yildirim Wolfe Frank-Wolfe"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_mvee_ext", nullptr, -1, methods
};

PyMODINIT_FUNC PyInit__mvee_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
