#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdlib.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef struct {
    double CDA0;
    double C_Lmax;
    double N_ult;
    double S_wetratio;
    double V_min;
    double W_0;
    double W_W_coeff1;
    double W_W_coeff2;
    double e;
    double k;
    double mu;
    double rho;
    double tau;
    /* Derived constants */
    double k_base;     /* W_W_coeff1 * N_ult * sqrt(W_0) / tau */
    double drag_coeff; /* 2.0 * sqrt(CDA0 / (M_PI * e)) */
    double stall_rhs;  /* 0.5 * rho * V_min * V_min * C_Lmax */
    PyObject *cond_id; /* borrowed ref */
} Cond;

static PyObject *k_num_conditions, *k_conditions, *k_condition_id;
static PyObject *k_CDA0, *k_C_Lmax, *k_N_ult, *k_S_wetratio, *k_V_min;
static PyObject *k_W_0, *k_W_W_coeff1, *k_W_W_coeff2, *k_e, *k_k, *k_mu, *k_rho, *k_tau;
static PyObject *k_A, *k_S, *k_avg_drag, *k_condition_results;
static PyObject *k_V, *k_W, *k_W_w, *k_C_L, *k_C_D, *k_C_f, *k_Re, *k_drag;

static inline double get_dict_double(PyObject *d, PyObject *key) {
    PyObject *v = PyDict_GetItem(d, key);
    if (PyFloat_CheckExact(v)) return PyFloat_AS_DOUBLE(v);
    return PyFloat_AsDouble(v);
}

/*
 * Evaluate objective F(x, y) = (1/n) sum_i drag_coeff_i * W_i(A, S) / sqrt(A*S)
 * plus gradient (gx, gy) and Hessian (hxx, hxy, hyy) w.r.t. x = log(A), y = log(S).
 * Also supports optional log-barrier term -mu * sum_i log(stall_rhs_i * S - W_i).
 *
 * Notice:
 *   A = exp(x), S = exp(y)
 *   K_i = k_base_i * exp(1.5 * x)  => dK/dx = 1.5 K, d2K/dx2 = 2.25 K
 *   B_i = W_0_i + c2_i * exp(y)    => dB/dy = c2*S, d2B/dy2 = c2*S
 *   D_i = sqrt(K_i^2 + 4 B_i)
 *   u_i = 0.5 * (K_i + D_i)
 *   W_i = u_i^2 = K_i * u_i + B_i
 *   Notice du/dK = u / D, du/dB = 1 / D
 *   So dW/dK = 2 u^2 / D = 2 W / D,  dW/dB = 2 u / D
 *   Let's compute derivatives w.r.t. x, y cleanly!
 */
static int eval_obj_grad_hess(
    const Cond *conds, int n, double x, double y, double barrier_mu,
    double *f_out, double *gx_out, double *gy_out,
    double *hxx_out, double *hxy_out, double *hyy_out
) {
    double A = exp(x);
    double S = exp(y);
    double inv_sqrt_AS = exp(-0.5 * (x + y));
    double A32 = exp(1.5 * x);
    double inv_n = 1.0 / (double)n;

    double f = 0.0, gx = 0.0, gy = 0.0;
    double hxx = 0.0, hxy = 0.0, hyy = 0.0;

    for (int i = 0; i < n; i++) {
        const Cond *c = &conds[i];
        double K = c->k_base * A32;
        double c2S = c->W_W_coeff2 * S;
        double B = c->W_0 + c2S;
        double D2 = K * K + 4.0 * B;
        double D = sqrt(D2);
        double invD = 1.0 / D;
        double invD3 = invD / D2;
        double u = 0.5 * (K + D);
        double W = u * u;

        /* Derivatives of K w.r.t. x and B w.r.t. y */
        double Kx = 1.5 * K;
        double Kxx = 2.25 * K;
        double By = c2S;
        double Byy = c2S;

        /* Derivatives of u w.r.t. x, y:
         * u_x = (u / D) * Kx
         * u_y = (1 / D) * By
         * D_x = (K / D) * Kx
         * D_y = (2 / D) * By
         */
        double ux = u * invD * Kx;
        double uy = invD * By;

        /* Second derivatives of u:
         * u_xx = (u/D)*Kxx + Kx * (ux*D - u*Dx)/D^2
         *      = (u/D)*Kxx + Kx^2 * (u/D - u*K/D^2) / D ... wait:
         * ux*D - u*Dx = u*Kx - u*K*Kx/D = u*Kx*(D - K)/D = u*Kx*(4B / (D*(D+K))) = (2B / D) * Kx?
         * Check directly: u = 0.5*(K + D), D = sqrt(K^2 + 4B)
         * dD/dK = K/D, d2D/dK2 = 4B / D^3
         * d2u/dK2 = 2B / D^3
         * d2u/dKdB = -K / D^3
         * d2u/dB2 = -2 / D^3
         */
        double uxx = (u * invD) * Kxx + (2.0 * B * invD3) * Kx * Kx;
        double uxy = (-K * invD3) * Kx * By;
        double uyy = invD * Byy + (-2.0 * invD3) * By * By;

        /* W = u^2 */
        double Wx = 2.0 * u * ux;
        double Wy = 2.0 * u * uy;
        double Wxx = 2.0 * (ux * ux + u * uxx);
        double Wxy = 2.0 * (ux * uy + u * uxy);
        double Wyy = 2.0 * (uy * uy + u * uyy);

        /* Contribution to drag_i = c->drag_coeff * exp(-0.5*(x+y)) * W */
        double scale = c->drag_coeff * inv_sqrt_AS * inv_n;
        double fi = scale * W;
        /* d(e^{-0.5(x+y)} W)/dx = e^{-0.5(x+y)} (Wx - 0.5 W) */
        double gxi = scale * (Wx - 0.5 * W);
        double gyi = scale * (Wy - 0.5 * W);
        double hxxi = scale * (Wxx - Wx + 0.25 * W);
        double hxyi = scale * (Wxy - 0.5 * Wx - 0.5 * Wy + 0.25 * W);
        double hyyi = scale * (Wyy - Wy + 0.25 * W);

        f += fi;
        gx += gxi;
        gy += gyi;
        hxx += hxxi;
        hxy += hxyi;
        hyy += hyyi;

        if (barrier_mu > 0.0) {
            /* Stall constraint: s_i = stall_rhs * S - W > 0 */
            double s = c->stall_rhs * S - W;
            if (s <= 0.0) return 0; /* infeasible */
            double inv_s = 1.0 / s;
            double inv_s2 = inv_s * inv_s;
            double sx = -Wx;
            double sy = c->stall_rhs * S - Wy;
            double sxx = -Wxx;
            double sxy = -Wxy;
            double syy = c->stall_rhs * S - Wyy;

            f -= barrier_mu * log(s);
            gx -= barrier_mu * sx * inv_s;
            gy -= barrier_mu * sy * inv_s;
            hxx -= barrier_mu * (sxx * inv_s - sx * sx * inv_s2);
            hxy -= barrier_mu * (sxy * inv_s - sx * sy * inv_s2);
            hyy -= barrier_mu * (syy * inv_s - sy * sy * inv_s2);
        }
    }

    *f_out = f;
    *gx_out = gx;
    *gy_out = gy;
    *hxx_out = hxx;
    *hxy_out = hxy;
    *hyy_out = hyy;
    return 1;
}

static int is_stall_feasible(const Cond *conds, int n, double x, double y, double margin) {
    double S = exp(y);
    double A32 = exp(1.5 * x);
    for (int i = 0; i < n; i++) {
        const Cond *c = &conds[i];
        double K = c->k_base * A32;
        double B = c->W_0 + c->W_W_coeff2 * S;
        double u = 0.5 * (K + sqrt(K * K + 4.0 * B));
        double W = u * u;
        if (c->stall_rhs * S - W <= margin) return 0;
    }
    return 1;
}

static void newton_2d(const Cond *conds, int n, double *x_io, double *y_io, double barrier_mu, int max_iter) {
    double x = *x_io, y = *y_io;
    double f, gx, gy, hxx, hxy, hyy;
    if (!eval_obj_grad_hess(conds, n, x, y, barrier_mu, &f, &gx, &gy, &hxx, &hxy, &hyy)) return;

    for (int it = 0; it < max_iter; it++) {
        double gnorm = fabs(gx) + fabs(gy);
        if (gnorm < 1e-12 * (1.0 + fabs(f))) break;

        /* Ensure 2x2 Hessian is PD (Levenberg-Marquardt damping if needed) */
        double det = hxx * hyy - hxy * hxy;
        double reg = 0.0;
        if (hxx <= 0.0 || hyy <= 0.0 || det <= 1e-18 * (hxx * hyy + 1.0)) {
            double tr = hxx + hyy;
            reg = fabs(tr) + 1e-6;
            hxx += reg;
            hyy += reg;
            det = hxx * hyy - hxy * hxy;
        }
        double dx = -(hyy * gx - hxy * gy) / det;
        double dy = -(-hxy * gx + hxx * gy) / det;

        /* Check descent */
        double gdotd = gx * dx + gy * dy;
        if (gdotd >= 0.0) {
            dx = -gx;
            dy = -gy;
            gdotd = -(gx * gx + gy * gy);
        }

        /* Clamp overly large steps */
        double step_norm = sqrt(dx * dx + dy * dy);
        if (step_norm > 4.0) {
            double sc = 4.0 / step_norm;
            dx *= sc;
            dy *= sc;
            gdotd *= sc;
        }

        /* Backtracking line search */
        double alpha = 1.0;
        double fn, gxn, gyn, hxxn, hxyn, hyyn;
        int accepted = 0;
        for (int ls = 0; ls < 40; ls++) {
            double xn = x + alpha * dx;
            double yn = y + alpha * dy;
            if (eval_obj_grad_hess(conds, n, xn, yn, barrier_mu, &fn, &gxn, &gyn, &hxxn, &hxyn, &hyyn)) {
                if (fn <= f + 1e-4 * alpha * gdotd) {
                    x = xn; y = yn;
                    f = fn; gx = gxn; gy = gyn;
                    hxx = hxxn; hxy = hxyn; hyy = hyyn;
                    accepted = 1;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if (!accepted) break;
        if (alpha * step_norm < 1e-13) break;
    }
    *x_io = x;
    *y_io = y;
}

static PyObject *solve_wing(PyObject *self, PyObject *problem) {
    PyObject *num_obj = PyDict_GetItem(problem, k_num_conditions);
    PyObject *conds_obj = PyDict_GetItem(problem, k_conditions);
    if (!num_obj || !conds_obj) {
        PyErr_SetString(PyExc_KeyError, "Missing num_conditions or conditions");
        return NULL;
    }
    int n = (int)PyLong_AsLong(num_obj);
    if (n <= 0) {
        PyObject *res = PyDict_New();
        PyDict_SetItem(res, k_A, PyList_New(0));
        PyDict_SetItem(res, k_S, PyList_New(0));
        PyDict_SetItem(res, k_avg_drag, PyFloat_FromDouble(0.0));
        PyDict_SetItem(res, k_condition_results, PyList_New(0));
        return res;
    }

    Cond stack_conds[64];
    Cond *conds = (n <= 64) ? stack_conds : (Cond *)malloc((size_t)n * sizeof(Cond));
    if (!conds) return PyErr_NoMemory();

    for (int i = 0; i < n; i++) {
        PyObject *cd = PyList_GET_ITEM(conds_obj, i);
        Cond *c = &conds[i];
        c->CDA0 = get_dict_double(cd, k_CDA0);
        c->C_Lmax = get_dict_double(cd, k_C_Lmax);
        c->N_ult = get_dict_double(cd, k_N_ult);
        c->S_wetratio = get_dict_double(cd, k_S_wetratio);
        c->V_min = get_dict_double(cd, k_V_min);
        c->W_0 = get_dict_double(cd, k_W_0);
        c->W_W_coeff1 = get_dict_double(cd, k_W_W_coeff1);
        c->W_W_coeff2 = get_dict_double(cd, k_W_W_coeff2);
        c->e = get_dict_double(cd, k_e);
        c->k = get_dict_double(cd, k_k);
        c->mu = get_dict_double(cd, k_mu);
        c->rho = get_dict_double(cd, k_rho);
        c->tau = get_dict_double(cd, k_tau);
        c->cond_id = PyDict_GetItem(cd, k_condition_id);

        c->k_base = c->W_W_coeff1 * c->N_ult * sqrt(c->W_0) / c->tau;
        c->drag_coeff = 2.0 * sqrt(c->CDA0 / (M_PI * c->e));
        c->stall_rhs = 0.5 * c->rho * c->V_min * c->V_min * c->C_Lmax;
    }

    /* Initial guess: A ~ 33, S ~ 130 (well within basin of convex problem) */
    double x = 3.5;
    double y = 4.8;
    newton_2d(conds, n, &x, &y, 0.0, 40);

    /* If any stall constraint is violated, solve with log-barrier interior point */
    if (!is_stall_feasible(conds, n, x, y, 0.0)) {
        /* Find a strictly stall-feasible starting point: decrease A, increase S */
        double xf = 0.0;
        double yf = y;
        for (int tries = 0; tries < 60 && !is_stall_feasible(conds, n, xf, yf, 1e-6); tries++) {
            yf += 0.5;
            xf -= 0.25;
        }
        if (is_stall_feasible(conds, n, xf, yf, 1e-12)) {
            x = xf; y = yf;
            double mu = 10.0;
            for (int outer = 0; outer < 12; outer++) {
                newton_2d(conds, n, &x, &y, mu, 30);
                mu *= 0.1;
            }
        }
    }

    double A = exp(x);
    double S = exp(y);
    double A32 = exp(1.5 * x);
    double sqrt_S_over_A = sqrt(S / A);

    PyObject *cond_results = PyList_New(n);
    double total_drag = 0.0;

    for (int i = 0; i < n; i++) {
        const Cond *c = &conds[i];
        double K = c->k_base * A32;
        double B = c->W_0 + c->W_W_coeff2 * S;
        double u = 0.5 * (K + sqrt(K * K + 4.0 * B));
        double W = u * u;
        double W_w = W - c->W_0;
        /* Exact optimal V when C_f ~ 0 */
        double V4 = (4.0 * W * W) / (M_PI * A * c->e * c->rho * c->rho * S * c->CDA0);
        double V = sqrt(sqrt(V4));
        double C_L = (2.0 * W) / (c->rho * V * V * S);
        double Re_min = c->rho * V * sqrt_S_over_A / c->mu;
        double Re = (Re_min > 1e55) ? Re_min * 10.0 : 1e55;
        double C_f = 0.074 / pow(Re, 0.2);
        double C_D = c->CDA0 / S + c->k * C_f * c->S_wetratio + (C_L * C_L) / (M_PI * A * c->e);
        double drag = 0.5 * c->rho * V * V * C_D * S;
        total_drag += drag;

        PyObject *rd = PyDict_New();
        PyDict_SetItem(rd, k_condition_id, c->cond_id);
        PyObject *oV = PyFloat_FromDouble(V);       PyDict_SetItem(rd, k_V, oV);       Py_DECREF(oV);
        PyObject *oW = PyFloat_FromDouble(W);       PyDict_SetItem(rd, k_W, oW);       Py_DECREF(oW);
        PyObject *oWw = PyFloat_FromDouble(W_w);    PyDict_SetItem(rd, k_W_w, oWw);    Py_DECREF(oWw);
        PyObject *oCL = PyFloat_FromDouble(C_L);    PyDict_SetItem(rd, k_C_L, oCL);    Py_DECREF(oCL);
        PyObject *oCD = PyFloat_FromDouble(C_D);    PyDict_SetItem(rd, k_C_D, oCD);    Py_DECREF(oCD);
        PyObject *oCf = PyFloat_FromDouble(C_f);    PyDict_SetItem(rd, k_C_f, oCf);    Py_DECREF(oCf);
        PyObject *oRe = PyFloat_FromDouble(Re);     PyDict_SetItem(rd, k_Re, oRe);     Py_DECREF(oRe);
        PyObject *oD = PyFloat_FromDouble(drag);    PyDict_SetItem(rd, k_drag, oD);    Py_DECREF(oD);
        PyList_SET_ITEM(cond_results, i, rd);
    }

    if (conds != stack_conds) free(conds);

    PyObject *res = PyDict_New();
    PyObject *oA = PyFloat_FromDouble(A);
    PyObject *oS = PyFloat_FromDouble(S);
    PyObject *oAD = PyFloat_FromDouble(total_drag / (double)n);
    PyDict_SetItem(res, k_A, oA); Py_DECREF(oA);
    PyDict_SetItem(res, k_S, oS); Py_DECREF(oS);
    PyDict_SetItem(res, k_avg_drag, oAD); Py_DECREF(oAD);
    PyDict_SetItem(res, k_condition_results, cond_results); Py_DECREF(cond_results);
    return res;
}

static PyMethodDef methods[] = {
    {"solve", solve_wing, METH_O, "Solve aircraft wing design GP via exact 2D Newton reduction"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_wing_ext", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__wing_ext(void) {
    PyObject *m = PyModule_Create(&moduledef);
    if (!m) return NULL;
    k_num_conditions = PyUnicode_InternFromString("num_conditions");
    k_conditions = PyUnicode_InternFromString("conditions");
    k_condition_id = PyUnicode_InternFromString("condition_id");
    k_CDA0 = PyUnicode_InternFromString("CDA0");
    k_C_Lmax = PyUnicode_InternFromString("C_Lmax");
    k_N_ult = PyUnicode_InternFromString("N_ult");
    k_S_wetratio = PyUnicode_InternFromString("S_wetratio");
    k_V_min = PyUnicode_InternFromString("V_min");
    k_W_0 = PyUnicode_InternFromString("W_0");
    k_W_W_coeff1 = PyUnicode_InternFromString("W_W_coeff1");
    k_W_W_coeff2 = PyUnicode_InternFromString("W_W_coeff2");
    k_e = PyUnicode_InternFromString("e");
    k_k = PyUnicode_InternFromString("k");
    k_mu = PyUnicode_InternFromString("mu");
    k_rho = PyUnicode_InternFromString("rho");
    k_tau = PyUnicode_InternFromString("tau");
    k_A = PyUnicode_InternFromString("A");
    k_S = PyUnicode_InternFromString("S");
    k_avg_drag = PyUnicode_InternFromString("avg_drag");
    k_condition_results = PyUnicode_InternFromString("condition_results");
    k_V = PyUnicode_InternFromString("V");
    k_W = PyUnicode_InternFromString("W");
    k_W_w = PyUnicode_InternFromString("W_w");
    k_C_L = PyUnicode_InternFromString("C_L");
    k_C_D = PyUnicode_InternFromString("C_D");
    k_C_f = PyUnicode_InternFromString("C_f");
    k_Re = PyUnicode_InternFromString("Re");
    k_drag = PyUnicode_InternFromString("drag");
    return m;
}
