#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cmath>
#include <vector>
#include <algorithm>

extern "C" {
void dgesv_(const int *n, const int *nrhs, double *a, const int *lda,
            int *ipiv, double *b, const int *ldb, int *info);
void dgemv_(const char *trans, const int *m, const int *n, const double *alpha,
            const double *a, const int *lda, const double *x, const int *incx,
            const double *beta, double *y, const int *incy);
}

static PyObject *g_key_vf = NULL;
static PyObject *g_key_pol = NULL;

static PyObject *solve_mdp(PyObject *self, PyObject *args) {
    int S, A;
    double gamma;
    PyObject *trans_obj, *rew_obj;
    if (!PyArg_ParseTuple(args, "iidOO", &S, &A, &gamma, &trans_obj, &rew_obj)) {
        return NULL;
    }

    const int SA = S * A;
    // P_flat stored as (S*A) rows x S cols in row-major => in Fortran column-major it is S x (S*A)!
    std::vector<double> P((size_t)SA * S);
    std::vector<double> r_exp((size_t)SA);

    // Parse transitions and compute expected reward r_exp[s, a] = sum_{s'} P[s,a,s'] * R[s,a,s']
    for (int s = 0; s < S; ++s) {
        PyObject *t_s = PyList_GET_ITEM(trans_obj, s);
        PyObject *r_s = PyList_GET_ITEM(rew_obj, s);
        for (int a = 0; a < A; ++a) {
            PyObject *t_sa = PyList_GET_ITEM(t_s, a);
            PyObject *r_sa = PyList_GET_ITEM(r_s, a);
            double *p_row = P.data() + (size_t)(s * A + a) * S;
            double acc = 0.0;
            for (int sp = 0; sp < S; ++sp) {
                double pv = PyFloat_AsDouble(PyList_GET_ITEM(t_sa, sp));
                double rv = PyFloat_AsDouble(PyList_GET_ITEM(r_sa, sp));
                p_row[sp] = pv;
                acc += pv * rv;
            }
            r_exp[(size_t)(s * A + a)] = acc;
        }
    }
    if (PyErr_Occurred()) return NULL;

    // Initialize greedy policy from immediate expected rewards
    std::vector<int> pi(S, 0);
    for (int s = 0; s < S; ++s) {
        int best_a = 0;
        double best_r = r_exp[(size_t)(s * A)];
        for (int a = 1; a < A; ++a) {
            double v = r_exp[(size_t)(s * A + a)];
            if (v > best_r) { best_r = v; best_a = a; }
        }
        pi[s] = best_a;
    }

    std::vector<double> M((size_t)S * S);
    std::vector<double> V(S, 0.0);
    std::vector<double> Q(SA);
    std::vector<int> ipiv(S);

    int nrhs = 1, inc1 = 1;
    double one = 1.0;
    char T_ch = 'T';

    // Howard's Policy Iteration
    for (int iter = 0; iter < 100; ++iter) {
        // Build column-major M = I - gamma * P^pi, and V = r^pi
        // M(s, sp) is at M[sp * S + s]
        for (int s = 0; s < S; ++s) {
            int a = pi[s];
            const double *p_row = P.data() + (size_t)(s * A + a) * S;
            V[s] = r_exp[(size_t)(s * A + a)];
            for (int sp = 0; sp < S; ++sp) {
                M[(size_t)sp * S + s] = -gamma * p_row[sp];
            }
            M[(size_t)s * S + s] += 1.0;
        }

        int info = 0;
        dgesv_(&S, &nrhs, M.data(), &S, ipiv.data(), V.data(), &S, &info);
        if (info != 0) break;

        // Compute Q = r_exp + gamma * P * V
        // In Fortran column-major, P is S x SA, so P^T * V is length SA!
        Q = r_exp;
        dgemv_(&T_ch, &S, &SA, &gamma, P.data(), &S, V.data(), &inc1, &one, Q.data(), &inc1);

        // Policy improvement
        bool changed = false;
        for (int s = 0; s < S; ++s) {
            int cur_a = pi[s];
            double cur_q = Q[(size_t)(s * A + cur_a)];
            int best_a = cur_a;
            double best_q = cur_q;
            for (int a = 0; a < A; ++a) {
                double qv = Q[(size_t)(s * A + a)];
                if (qv > best_q + 1e-12) {
                    best_q = qv;
                    best_a = a;
                }
            }
            if (best_a != cur_a) {
                pi[s] = best_a;
                changed = true;
            }
        }
        if (!changed) break;
    }

    // Final policy extraction matching reference tie-breaking (best_rhs + 1e-8)
    Q = r_exp;
    dgemv_(&T_ch, &S, &SA, &gamma, P.data(), &S, V.data(), &inc1, &one, Q.data(), &inc1);
    for (int s = 0; s < S; ++s) {
        int best_a = 0;
        double best_rhs = -1e10;
        for (int a = 0; a < A; ++a) {
            double rhs = Q[(size_t)(s * A + a)];
            if (rhs > best_rhs + 1e-8) {
                best_rhs = rhs;
                best_a = a;
            }
        }
        pi[s] = best_a;
    }

    PyObject *vf_list = PyList_New(S);
    PyObject *pol_list = PyList_New(S);
    for (int s = 0; s < S; ++s) {
        PyList_SET_ITEM(vf_list, s, PyFloat_FromDouble(V[s]));
        PyList_SET_ITEM(pol_list, s, PyLong_FromLong(pi[s]));
    }

    PyObject *res = _PyDict_NewPresized(2);
    PyDict_SetItem(res, g_key_vf, vf_list);
    PyDict_SetItem(res, g_key_pol, pol_list);
    Py_DECREF(vf_list);
    Py_DECREF(pol_list);
    return res;
}

static PyMethodDef MdpMethods[] = {
    {"solve_mdp", solve_mdp, METH_VARARGS, "Fast Howard Policy Iteration MDP solver."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef mdpmodule = {
    PyModuleDef_HEAD_INIT,
    "_mdp_ext",
    NULL,
    -1,
    MdpMethods
};

PyMODINIT_FUNC PyInit__mdp_ext(void) {
    PyObject *m = PyModule_Create(&mdpmodule);
    if (!m) return NULL;
    g_key_vf = PyUnicode_InternFromString("value_function");
    g_key_pol = PyUnicode_InternFromString("policy");
    return m;
}
