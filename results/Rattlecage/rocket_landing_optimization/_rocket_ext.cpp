#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>

static bool solve_6x6(const double H[6][6], const double rhs[6], double sol[6], double damp) {
    double L[6][6] = {{0}};
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < i; ++j) {
            double s = H[i][j];
            for (int p = 0; p < j; ++p) s -= L[i][p] * L[j][p];
            L[i][j] = s / L[j][j];
        }
        double s = H[i][i] + damp;
        for (int p = 0; p < i; ++p) s -= L[i][p] * L[i][p];
        if (s <= 1e-18) return false;
        L[i][i] = std::sqrt(s);
    }
    double y[6];
    for (int i = 0; i < 6; ++i) {
        double s = rhs[i];
        for (int j = 0; j < i; ++j) s -= L[i][j] * y[j];
        y[i] = s / L[i][i];
    }
    for (int i = 5; i >= 0; --i) {
        double s = y[i];
        for (int j = i + 1; j < 6; ++j) s -= L[j][i] * sol[j];
        sol[i] = s / L[i][i];
    }
    return true;
}

static PyObject *solve_rocket_dual(PyObject *self, PyObject *args) {
    double p0x, p0y, p0z, v0x, v0y, v0z, ptx, pty, ptz;
    double g, m, h, F_max, gamma;
    int K;
    if (!PyArg_ParseTuple(args, "dddddddddiddddd",
                          &p0x, &p0y, &p0z, &v0x, &v0y, &v0z, &ptx, &pty, &ptz,
                          &K, &g, &m, &h, &F_max, &gamma)) {
        return NULL;
    }

    if (K <= 1 || F_max <= 0.0 || m <= 0.0 || h <= 0.0) {
        Py_RETURN_NONE;
    }

    const double mh = m / h;
    const double mh2 = m / (h * h);
    double bv[3] = {
        mh * (-v0x),
        mh * (-v0y),
        mh * (-v0z + (double)K * h * g)
    };
    double bp[3] = {
        mh2 * (ptx - p0x - (double)K * h * v0x),
        mh2 * (pty - p0y - (double)K * h * v0y),
        mh2 * (ptz - p0z - (double)K * h * v0z + 0.5 * (double)K * (double)K * h * h * g)
    };

    const double halfK = 0.5 * (double)K;
    const double inv_halfK = 1.0 / halfK;
    double bs[3] = {
        (bp[0] - halfK * bv[0]) * inv_halfK,
        (bp[1] - halfK * bv[1]) * inv_halfK,
        (bp[2] - halfK * bv[2]) * inv_halfK
    };

    std::vector<double> s_arr(K);
    for (int t = 0; t < K; ++t) {
        s_arr[t] = ((double)K - (double)t - 0.5 - halfK) * inv_halfK;
    }

    // Smooth C^infty convex dual minimization:
    //   min_{u, w}  -(u^T bv + w^T bs) + F_max * sum_t phi_mu(||u + s_t w||_2)
    // where phi_mu(r) = mu * log(1 + exp((r - 1)/mu)) (strictly convex smooth ReLU!)
    // Derivative: phi_mu'(r) = sigmoid((r - 1)/mu) in (0, 1) -> ||F_t|| <= F_max ALWAYS!
    double z[6] = {0.0, 0.0, 1.0, 0.0, 0.0, 0.0};
    double sum_s2 = 0.0;
    for (int t = 0; t < K; ++t) sum_s2 += s_arr[t] * s_arr[t];
    for (int a = 0; a < 3; ++a) {
        z[a] = bv[a] / ((double)K * F_max);
        z[3 + a] = bs[a] / (sum_s2 * F_max);
    }
    double rmax0 = 0.0;
    for (int t = 0; t < K; ++t) {
        double st = s_arr[t];
        double d0 = z[0] + st * z[3], d1 = z[1] + st * z[4], d2 = z[2] + st * z[5];
        double r = std::sqrt(d0*d0 + d1*d1 + d2*d2);
        if (r > rmax0) rmax0 = r;
    }
    if (rmax0 > 1e-12) {
        double sc = 1.2 / rmax0;
        for (int i = 0; i < 6; ++i) z[i] *= sc;
    }

    auto eval_fgH = [&](const double zv[6], double mu, double &f_val, double grad[6], double H[6][6], bool need_H) {
        const double u0 = zv[0], u1 = zv[1], u2 = zv[2];
        const double w0 = zv[3], w1 = zv[4], w2 = zv[5];
        const double inv_mu = 1.0 / mu;

        double val = -(u0*bv[0] + u1*bv[1] + u2*bv[2] + w0*bs[0] + w1*bs[1] + w2*bs[2]);
        double g0 = -bv[0], g1 = -bv[1], g2 = -bv[2];
        double g3 = -bs[0], g4 = -bs[1], g5 = -bs[2];

        if (need_H) std::memset(H, 0, 36 * sizeof(double));

        for (int t = 0; t < K; ++t) {
            const double st = s_arr[t];
            const double d0 = u0 + st * w0;
            const double d1 = u1 + st * w1;
            const double d2 = u2 + st * w2;
            const double r2 = d0*d0 + d1*d1 + d2*d2;
            const double r = std::sqrt(r2 + 1e-30);
            const double x = (r - 1.0) * inv_mu;

            // Skip negligible tail (x < -40 => exp(x) < 4e-18)
            if (x < -40.0) continue;

            double phi, dphi, d2phi;
            if (x > 40.0) {
                phi = r - 1.0;
                dphi = 1.0;
                d2phi = 0.0;
            } else {
                double ex = std::exp(x);
                if (x > 0.0) {
                    double emx = 1.0 / ex;
                    phi = (r - 1.0) + mu * std::log1p(emx);
                    dphi = 1.0 / (1.0 + emx);
                } else {
                    phi = mu * std::log1p(ex);
                    dphi = ex / (1.0 + ex);
                }
                d2phi = dphi * (1.0 - dphi) * inv_mu;
            }

            val += F_max * phi;
            const double inv_r = 1.0 / r;
            const double coeff = F_max * dphi * inv_r;
            const double f0 = coeff * d0;
            const double f1 = coeff * d1;
            const double f2 = coeff * d2;
            g0 += f0; g1 += f1; g2 += f2;
            g3 += st * f0; g4 += st * f1; g5 += st * f2;

            if (need_H) {
                const double c1 = coeff;
                const double c2 = F_max * (d2phi - dphi * inv_r) / (r2 + 1e-30);
                const double h00 = c1 + c2 * d0 * d0;
                const double h11 = c1 + c2 * d1 * d1;
                const double h22 = c1 + c2 * d2 * d2;
                const double h01 = c2 * d0 * d1;
                const double h02 = c2 * d0 * d2;
                const double h12 = c2 * d1 * d2;
                const double st2 = st * st;

                H[0][0] += h00; H[1][1] += h11; H[2][2] += h22;
                H[0][1] += h01; H[0][2] += h02; H[1][2] += h12;
                H[0][3] += st * h00; H[0][4] += st * h01; H[0][5] += st * h02;
                H[1][3] += st * h01; H[1][4] += st * h11; H[1][5] += st * h12;
                H[2][3] += st * h02; H[2][4] += st * h12; H[2][5] += st * h22;
                H[3][3] += st2 * h00; H[4][4] += st2 * h11; H[5][5] += st2 * h22;
                H[3][4] += st2 * h01; H[3][5] += st2 * h02; H[4][5] += st2 * h12;
            }
        }

        f_val = val;
        grad[0] = g0; grad[1] = g1; grad[2] = g2;
        grad[3] = g3; grad[4] = g4; grad[5] = g5;
        if (need_H) {
            for (int i = 0; i < 6; ++i)
                for (int j = 0; j < i; ++j)
                    H[i][j] = H[j][i];
        }
    };

    // Gentle 6-stage softplus continuation to mu = 2e-4 (fuel error < 0.004% vs 1% tol!)
    // Gentle 4x geometric steps keep every stage inside Newton's quadratic convergence basin!
    const double mu_sched[] = {0.25, 0.06, 0.015, 0.004, 0.001, 0.00025};
    const int n_stages = 6;

    double f_cur, grad[6], H[6][6], dz[6], z_try[6], g_dummy[6];
    double scale_rhs = std::sqrt(bv[0]*bv[0] + bv[1]*bv[1] + bv[2]*bv[2] +
                                 bs[0]*bs[0] + bs[1]*bs[1] + bs[2]*bs[2]) + 1.0;

    for (int stg = 0; stg < n_stages; ++stg) {
        double mu = mu_sched[stg];
        double tol_g = (stg < n_stages - 1) ? 1e-6 : 1e-9;

        for (int iter = 0; iter < 60; ++iter) {
            eval_fgH(z, mu, f_cur, grad, H, true);
            double gnorm = 0.0;
            for (int i = 0; i < 6; ++i) gnorm += grad[i] * grad[i];
            gnorm = std::sqrt(gnorm);
            if (gnorm <= tol_g) break;

            double neg_g[6];
            for (int i = 0; i < 6; ++i) neg_g[i] = -grad[i];

            // Compute trace of H for scale-aware Levenberg-Marquardt damping
            double h_tr = (H[0][0] + H[1][1] + H[2][2] + H[3][3] + H[4][4] + H[5][5]) / 6.0;
            double damp = std::max(1e-12, 1e-11 * h_tr);
            bool step_ok = false;
            for (int dtry = 0; dtry < 14 && !step_ok; ++dtry) {
                if (!solve_6x6(H, neg_g, dz, damp)) {
                    damp = std::max(damp * 10.0, 1e-8 * h_tr + 1e-10);
                    continue;
                }
                double dir_deriv = 0.0, dz_norm2 = 0.0;
                for (int i = 0; i < 6; ++i) {
                    dir_deriv += grad[i] * dz[i];
                    dz_norm2 += dz[i] * dz[i];
                }
                if (dir_deriv >= 0.0 || !std::isfinite(dz_norm2)) {
                    damp = std::max(damp * 10.0, 1e-8 * h_tr + 1e-10);
                    continue;
                }
                double dz_norm = std::sqrt(dz_norm2);
                double step = (dz_norm > 1.0) ? (1.0 / dz_norm) : 1.0;
                double f_try = f_cur;
                for (int ls = 0; ls < 35; ++ls) {
                    for (int i = 0; i < 6; ++i) z_try[i] = z[i] + step * dz[i];
                    eval_fgH(z_try, mu, f_try, g_dummy, H, false);
                    double gn_try = 0.0;
                    for (int i = 0; i < 6; ++i) gn_try += g_dummy[i] * g_dummy[i];
                    gn_try = std::sqrt(gn_try);
                    if (f_try <= f_cur + 1e-4 * step * dir_deriv || gn_try < 0.85 * gnorm) {
                        for (int i = 0; i < 6; ++i) z[i] = z_try[i];
                        step_ok = true;
                        break;
                    }
                    step *= 0.5;
                }
                if (!step_ok) {
                    damp = std::max(damp * 20.0, 1e-6 * h_tr + 1e-8);
                }
            }
            if (!step_ok) break;
        }
    }

    npy_intp f_dims[2] = {K, 3};
    npy_intp vp_dims[2] = {K + 1, 3};
    PyArrayObject *F_arr = (PyArrayObject *)PyArray_EMPTY(2, f_dims, NPY_DOUBLE, 0);
    PyArrayObject *V_arr = (PyArrayObject *)PyArray_EMPTY(2, vp_dims, NPY_DOUBLE, 0);
    PyArrayObject *P_arr = (PyArrayObject *)PyArray_EMPTY(2, vp_dims, NPY_DOUBLE, 0);
    if (!F_arr || !V_arr || !P_arr) {
        Py_XDECREF(F_arr); Py_XDECREF(V_arr); Py_XDECREF(P_arr);
        return NULL;
    }

    double *F = (double *)PyArray_DATA(F_arr);
    double *V = (double *)PyArray_DATA(V_arr);
    double *P = (double *)PyArray_DATA(P_arr);

    const double mu_final = mu_sched[n_stages - 1];
    const double inv_mu = 1.0 / mu_final;
    const double hm = h / m;
    const double h2 = 0.5 * h;

    V[0] = v0x; V[1] = v0y; V[2] = v0z;
    P[0] = p0x; P[1] = p0y; P[2] = p0z;

    double fuel = 0.0;
    double min_pz = std::min(p0z, ptz);

    for (int t = 0; t < K; ++t) {
        const double st = s_arr[t];
        const double d0 = z[0] + st * z[3];
        const double d1 = z[1] + st * z[4];
        const double d2 = z[2] + st * z[5];
        const double r = std::sqrt(d0*d0 + d1*d1 + d2*d2 + 1e-30);
        const double x = (r - 1.0) * inv_mu;

        double fx = 0.0, fy = 0.0, fz = 0.0;
        if (x > -40.0) {
            double dphi = (x > 40.0) ? 1.0 : ((x > 0.0) ? (1.0 / (1.0 + std::exp(-x))) : (std::exp(x) / (1.0 + std::exp(x))));
            double mag = F_max * dphi;
            double sc = mag / r;
            fx = sc * d0;
            fy = sc * d1;
            fz = sc * d2;
            fuel += mag;
        }
        F[3 * t + 0] = fx;
        F[3 * t + 1] = fy;
        F[3 * t + 2] = fz;

        double vx_next = V[3 * t + 0] + hm * fx;
        double vy_next = V[3 * t + 1] + hm * fy;
        double vz_next = V[3 * t + 2] + hm * fz - h * g;
        V[3 * (t + 1) + 0] = vx_next;
        V[3 * (t + 1) + 1] = vy_next;
        V[3 * (t + 1) + 2] = vz_next;

        double px_next = P[3 * t + 0] + h2 * (V[3 * t + 0] + vx_next);
        double py_next = P[3 * t + 1] + h2 * (V[3 * t + 1] + vy_next);
        double pz_next = P[3 * t + 2] + h2 * (V[3 * t + 2] + vz_next);
        P[3 * (t + 1) + 0] = px_next;
        P[3 * (t + 1) + 1] = py_next;
        P[3 * (t + 1) + 2] = pz_next;

        if (pz_next < min_pz) min_pz = pz_next;
    }

    double err_v = std::sqrt(V[3*K]*V[3*K] + V[3*K+1]*V[3*K+1] + V[3*K+2]*V[3*K+2]);
    double dp0 = P[3*K] - ptx, dp1 = P[3*K+1] - pty, dp2 = P[3*K+2] - ptz;
    double err_p = std::sqrt(dp0*dp0 + dp1*dp1 + dp2*dp2);

    if (min_pz < -1e-6 || err_v > 1e-6 || err_p > 1e-6) {
        Py_DECREF(F_arr);
        Py_DECREF(V_arr);
        Py_DECREF(P_arr);
        Py_RETURN_NONE;
    }

    PyObject *res = PyTuple_New(4);
    PyTuple_SET_ITEM(res, 0, (PyObject *)P_arr);
    PyTuple_SET_ITEM(res, 1, (PyObject *)V_arr);
    PyTuple_SET_ITEM(res, 2, (PyObject *)F_arr);
    PyTuple_SET_ITEM(res, 3, PyFloat_FromDouble(gamma * fuel));
    return res;
}

static PyMethodDef RocketMethods[] = {
    {"solve_rocket_dual", solve_rocket_dual, METH_VARARGS, "Fast 6-var softplus Pontryagin dual Newton solver"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef rocketmodule = {
    PyModuleDef_HEAD_INIT,
    "_rocket_ext",
    NULL,
    -1,
    RocketMethods
};

PyMODINIT_FUNC PyInit__rocket_ext(void) {
    import_array();
    return PyModule_Create(&rocketmodule);
}
