#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cblas.h>

extern "C" {
void dgesv_(const int* n, const int* nrhs, double* a, const int* lda, int* ipiv,
            double* b, const int* ldb, int* info);
}

static bool extract_double_list(PyObject* obj, int n, std::vector<double>& out) {
    if (!PyList_Check(obj) || PyList_GET_SIZE(obj) != n) return false;
    out.resize(n);
    PyObject** items = ((PyListObject*)obj)->ob_item;
    for (int i = 0; i < n; ++i) {
        PyObject* o = items[i];
        double v = PyFloat_CheckExact(o) ? PyFloat_AS_DOUBLE(o) : PyFloat_AsDouble(o);
        if (PyErr_Occurred()) { PyErr_Clear(); return false; }
        out[i] = v;
    }
    return true;
}

static PyObject* solve_power_control(PyObject* self, PyObject* args) {
    PyObject *G_obj, *sig_obj, *pmin_obj, *pmax_obj;
    double S_min;
    if (!PyArg_ParseTuple(args, "OOOOd", &G_obj, &sig_obj, &pmin_obj, &pmax_obj, &S_min)) {
        return nullptr;
    }
    if (!PyList_Check(G_obj)) Py_RETURN_NONE;
    int n = (int)PyList_GET_SIZE(G_obj);
    if (n <= 0) Py_RETURN_NONE;

    std::vector<double> sigma, pmin, pmax;
    if (!extract_double_list(sig_obj, n, sigma) ||
        !extract_double_list(pmin_obj, n, pmin) ||
        !extract_double_list(pmax_obj, n, pmax)) {
        Py_RETURN_NONE;
    }
    if (S_min < 0.0) Py_RETURN_NONE;

    // Parse G (n x n) and build normalized F and u
    std::vector<double> G((size_t)n * n);
    std::vector<double> F((size_t)n * n);
    std::vector<double> u(n);
    PyObject** rows = ((PyListObject*)G_obj)->ob_item;

    for (int i = 0; i < n; ++i) {
        PyObject* row = rows[i];
        if (!PyList_Check(row) || PyList_GET_SIZE(row) != n) Py_RETURN_NONE;
        PyObject** cells = ((PyListObject*)row)->ob_item;
        double* grow = &G[(size_t)i * n];
        for (int j = 0; j < n; ++j) {
            PyObject* o = cells[j];
            double v = PyFloat_CheckExact(o) ? PyFloat_AS_DOUBLE(o) : PyFloat_AsDouble(o);
            if (PyErr_Occurred() || v < 0.0) { PyErr_Clear(); Py_RETURN_NONE; }
            grow[j] = v;
        }
        double gii = grow[i];
        if (gii <= 0.0 || sigma[i] < 0.0 || pmin[i] < 0.0) Py_RETURN_NONE;
        double scale = S_min / gii;
        u[i] = scale * sigma[i];
        double* frow = &F[(size_t)i * n];
        for (int j = 0; j < n; ++j) {
            frow[j] = (i == j) ? 0.0 : (scale * grow[j]);
        }
    }

    // Howard's Policy Iteration (Exact Active-Set Semismooth Newton)
    // Finds unique componentwise minimum fixed point P = max(pmin, F P + u)
    std::vector<uint8_t> active(n, 1);
    std::vector<double> P(n, 0.0);
    std::vector<double> FPu(n, 0.0);
    std::vector<int> act_idx;
    act_idx.reserve(n);
    std::vector<double> M;
    std::vector<double> rhs;
    std::vector<int> ipiv(n);

    bool converged = false;
    for (int iter = 0; iter < 25; ++iter) {
        act_idx.clear();
        for (int i = 0; i < n; ++i) {
            if (active[i]) act_idx.push_back(i);
            else P[i] = pmin[i];
        }
        int k = (int)act_idx.size();
        if (k > 0) {
            M.resize((size_t)k * k);
            rhs.resize(k);
            for (int a = 0; a < k; ++a) {
                int i = act_idx[a];
                const double* frow = &F[(size_t)i * n];
                double r = u[i];
                for (int j = 0; j < n; ++j) {
                    if (!active[j]) r += frow[j] * pmin[j];
                }
                rhs[a] = r;
                // Column-major M[a + b*k] = (a==b ? 1 : 0) - F[i, act_idx[b]]
                for (int b = 0; b < k; ++b) {
                    int j = act_idx[b];
                    M[(size_t)b * k + a] = (a == b ? 1.0 : 0.0) - frow[j];
                }
            }
            int nrhs = 1, info = 0;
            dgesv_(&k, &nrhs, M.data(), &k, ipiv.data(), rhs.data(), &k, &info);
            if (info != 0) Py_RETURN_NONE;
            for (int a = 0; a < k; ++a) {
                P[act_idx[a]] = rhs[a];
            }
        }

        // Compute FPu = F @ P + u
        std::copy(u.begin(), u.end(), FPu.begin());
        cblas_dgemv(CblasRowMajor, CblasNoTrans, n, n, 1.0, F.data(), n, P.data(), 1, 1.0, FPu.data(), 1);

        bool changed = false;
        for (int i = 0; i < n; ++i) {
            if (active[i]) {
                if (P[i] < pmin[i] - 1e-13) {
                    active[i] = 0;
                    changed = true;
                }
            } else {
                if (FPu[i] > pmin[i] + 1e-13) {
                    active[i] = 1;
                    changed = true;
                }
            }
        }
        if (!changed) {
            converged = true;
            break;
        }
    }

    if (!converged) Py_RETURN_NONE;

    // Clamp tiny numerical undershoots and verify feasibility against all constraints
    double obj = 0.0;
    for (int i = 0; i < n; ++i) {
        if (P[i] < pmin[i]) P[i] = pmin[i];
        if (!std::isfinite(P[i]) || P[i] < 0.0 || P[i] > pmax[i] + 1e-7) {
            Py_RETURN_NONE;
        }
        obj += P[i];
    }

    // Re-verify SINR constraints after clamping
    std::copy(u.begin(), u.end(), FPu.begin());
    cblas_dgemv(CblasRowMajor, CblasNoTrans, n, n, 1.0, F.data(), n, P.data(), 1, 1.0, FPu.data(), 1);
    for (int i = 0; i < n; ++i) {
        if (P[i] + 1e-9 < FPu[i]) Py_RETURN_NONE;
    }

    PyObject* p_list = PyList_New(n);
    for (int i = 0; i < n; ++i) {
        PyList_SET_ITEM(p_list, i, PyFloat_FromDouble(P[i]));
    }
    return Py_BuildValue("(Nd)", p_list, obj);
}

static PyMethodDef Methods[] = {
    {"solve_power_control", solve_power_control, METH_VARARGS, "Exact policy-iteration power control solver"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_pc_ext", nullptr, -1, Methods
};

PyMODINIT_FUNC PyInit__pc_ext(void) {
    return PyModule_Create(&moduledef);
}
