#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <vector>
#include <cmath>
#include <algorithm>
#include <limits>

static PyObject* solve_single_battery(PyObject* self, PyObject* args) {
    PyObject* p_obj;
    PyObject* u_obj;
    double Q, C, D, eta, deg_cost;
    if (!PyArg_ParseTuple(args, "OOddddd", &p_obj, &u_obj, &Q, &C, &D, &eta, &deg_cost)) {
        return NULL;
    }

    PyObject* p_seq = PySequence_Fast(p_obj, "p must be a sequence");
    PyObject* u_seq = PySequence_Fast(u_obj, "u must be a sequence");
    if (!p_seq || !u_seq) {
        Py_XDECREF(p_seq);
        Py_XDECREF(u_seq);
        return NULL;
    }

    Py_ssize_t T = PySequence_Fast_GET_SIZE(p_seq);
    if (PySequence_Fast_GET_SIZE(u_seq) != T) {
        Py_DECREF(p_seq);
        Py_DECREF(u_seq);
        PyErr_SetString(PyExc_ValueError, "p and u length mismatch");
        return NULL;
    }

    std::vector<double> p(T), u(T);
    PyObject** p_items = PySequence_Fast_ITEMS(p_seq);
    PyObject** u_items = PySequence_Fast_ITEMS(u_seq);
    for (Py_ssize_t t = 0; t < T; ++t) {
        p[t] = PyFloat_CheckExact(p_items[t]) ? PyFloat_AS_DOUBLE(p_items[t]) : PyFloat_AsDouble(p_items[t]);
        u[t] = PyFloat_CheckExact(u_items[t]) ? PyFloat_AS_DOUBLE(u_items[t]) : PyFloat_AsDouble(u_items[t]);
    }
    Py_DECREF(p_seq);
    Py_DECREF(u_seq);
    if (PyErr_Occurred()) return NULL;

    const double inv_eta = 1.0 / eta;
    const double cap_ch = eta * C;

    std::vector<double> cap_dis(T), cost_ch(T), cost_dis(T);
    for (Py_ssize_t t = 0; t < T; ++t) {
        double max_cout = std::min(D, std::max(0.0, u[t]));
        cap_dis[t] = max_cout * inv_eta;
        cost_ch[t] = (p[t] + deg_cost) * inv_eta;
        cost_dis[t] = (-p[t] + deg_cost) * eta;
    }

    // Flows on wheel graph:
    // ep[t] in [0, cap_ch]: stored energy added by charging at t
    // em[t] in [0, cap_dis[t]]: stored energy removed by discharging at t
    // q[t] in [0, Q]: battery charge entering step t, q[(t+1)%T] = q[t] + ep[t] - em[t]
    std::vector<double> ep(T, 0.0), em(T, 0.0), q(T, 0.0);
    std::vector<double> in_cost(T), in_cap(T), out_cost(T), out_cap(T);
    std::vector<int> in_type(T), out_type(T);

    const double EPS = 1e-12;
    const double INF = 1e300;
    const int max_iter = std::max<int>(5000, (int)(20 * T));

    bool converged = false;
    for (int iter = 0; iter < max_iter; ++iter) {
        for (Py_ssize_t t = 0; t < T; ++t) {
            // S -> t: prefer cancelling discharge (cost -cost_dis[t]) over new charge (+cost_ch[t])
            if (em[t] > EPS) {
                in_cost[t] = -cost_dis[t];
                in_cap[t] = em[t];
                in_type[t] = 1; // cancel discharge
            } else if (cap_ch - ep[t] > EPS) {
                in_cost[t] = cost_ch[t];
                in_cap[t] = cap_ch - ep[t];
                in_type[t] = 2; // new charge
            } else {
                in_cost[t] = INF;
                in_cap[t] = 0.0;
                in_type[t] = 0;
            }

            // t -> S: prefer cancelling charge (cost -cost_ch[t]) over new discharge (+cost_dis[t])
            if (ep[t] > EPS) {
                out_cost[t] = -cost_ch[t];
                out_cap[t] = ep[t];
                out_type[t] = 1; // cancel charge
            } else if (cap_dis[t] - em[t] > EPS) {
                out_cost[t] = cost_dis[t];
                out_cap[t] = cap_dis[t] - em[t];
                out_type[t] = 2; // new discharge
            } else {
                out_cost[t] = INF;
                out_cap[t] = 0.0;
                out_type[t] = 0;
            }
        }

        double best_cost = -1e-11;
        Py_ssize_t best_i = -1, best_j = -1;
        int best_dir = 0; // +1 clockwise, -1 counter-clockwise

        // Check clockwise: enter at i, walk t -> (t+1)%T using edge q[(t+1)%T] < Q, leave at j
        {
            double cur_in_cost = INF;
            Py_ssize_t cur_in_node = -1;
            for (Py_ssize_t step = 0; step < 2 * T; ++step) {
                Py_ssize_t t = step % T;
                if (in_type[t] != 0 && in_cost[t] < cur_in_cost) {
                    cur_in_cost = in_cost[t];
                    cur_in_node = t;
                }
                if (cur_in_node != -1 && out_type[t] != 0) {
                    double c = cur_in_cost + out_cost[t];
                    if (c < best_cost) {
                        best_cost = c;
                        best_i = cur_in_node;
                        best_j = t;
                        best_dir = 1;
                    }
                }
                Py_ssize_t nxt = (t + 1 == T) ? 0 : (t + 1);
                if (Q - q[nxt] <= EPS) {
                    cur_in_cost = INF;
                    cur_in_node = -1;
                }
            }
        }

        // Check counter-clockwise: enter at i, walk t -> (t-1+T)%T using edge q[t] > 0, leave at j
        {
            double cur_in_cost = INF;
            Py_ssize_t cur_in_node = -1;
            for (Py_ssize_t step = 0; step < 2 * T; ++step) {
                Py_ssize_t t = (2 * T - 1 - step) % T;
                if (in_type[t] != 0 && in_cost[t] < cur_in_cost) {
                    cur_in_cost = in_cost[t];
                    cur_in_node = t;
                }
                if (cur_in_node != -1 && out_type[t] != 0) {
                    double c = cur_in_cost + out_cost[t];
                    if (c < best_cost) {
                        best_cost = c;
                        best_i = cur_in_node;
                        best_j = t;
                        best_dir = -1;
                    }
                }
                if (q[t] <= EPS) {
                    cur_in_cost = INF;
                    cur_in_node = -1;
                }
            }
        }

        if (best_dir == 0) {
            converged = true;
            break;
        }

        double delta = std::min(in_cap[best_i], out_cap[best_j]);
        if (best_i != best_j) {
            if (best_dir == 1) {
                Py_ssize_t t = best_i;
                while (t != best_j) {
                    Py_ssize_t nxt = (t + 1 == T) ? 0 : (t + 1);
                    double rem = Q - q[nxt];
                    if (rem < delta) delta = rem;
                    t = nxt;
                }
            } else {
                Py_ssize_t t = best_i;
                while (t != best_j) {
                    double rem = q[t];
                    if (rem < delta) delta = rem;
                    t = (t == 0) ? (T - 1) : (t - 1);
                }
            }
        }

        if (delta <= EPS) {
            converged = true;
            break;
        }

        // Apply flow augmentation
        if (in_type[best_i] == 1) {
            em[best_i] -= delta;
            if (em[best_i] < 0.0) em[best_i] = 0.0;
        } else {
            ep[best_i] += delta;
            if (ep[best_i] > cap_ch) ep[best_i] = cap_ch;
        }

        if (out_type[best_j] == 1) {
            ep[best_j] -= delta;
            if (ep[best_j] < 0.0) ep[best_j] = 0.0;
        } else {
            em[best_j] += delta;
            if (em[best_j] > cap_dis[best_j]) em[best_j] = cap_dis[best_j];
        }

        if (best_i != best_j) {
            if (best_dir == 1) {
                Py_ssize_t t = best_i;
                while (t != best_j) {
                    Py_ssize_t nxt = (t + 1 == T) ? 0 : (t + 1);
                    q[nxt] += delta;
                    if (q[nxt] > Q) q[nxt] = Q;
                    t = nxt;
                }
            } else {
                Py_ssize_t t = best_i;
                while (t != best_j) {
                    q[t] -= delta;
                    if (q[t] < 0.0) q[t] = 0.0;
                    t = (t == 0) ? (T - 1) : (t - 1);
                }
            }
        }
    }

    if (!converged) {
        Py_RETURN_NONE;
    }

    // Recompute exact outputs and costs
    PyObject* q_list = PyList_New(T);
    PyObject* c_list = PyList_New(T);
    PyObject* cin_list = PyList_New(T);
    PyObject* cout_list = PyList_New(T);
    if (!q_list || !c_list || !cin_list || !cout_list) {
        Py_XDECREF(q_list); Py_XDECREF(c_list); Py_XDECREF(cin_list); Py_XDECREF(cout_list);
        return NULL;
    }

    double cost_without = 0.0;
    double cost_with = 0.0;
    for (Py_ssize_t t = 0; t < T; ++t) {
        double ci = ep[t] * inv_eta;
        double co = em[t] * eta;
        double cn = ci - co;
        cost_without += p[t] * u[t];
        cost_with += p[t] * (u[t] + cn) + deg_cost * (ci + co);
        PyList_SET_ITEM(q_list, t, PyFloat_FromDouble(q[t]));
        PyList_SET_ITEM(c_list, t, PyFloat_FromDouble(cn));
        PyList_SET_ITEM(cin_list, t, PyFloat_FromDouble(ci));
        PyList_SET_ITEM(cout_list, t, PyFloat_FromDouble(co));
    }

    double savings = cost_without - cost_with;
    double savings_pct = (cost_without != 0.0) ? (100.0 * savings / cost_without) : 0.0;

    PyObject* res = PyTuple_New(7);
    PyTuple_SET_ITEM(res, 0, q_list);
    PyTuple_SET_ITEM(res, 1, c_list);
    PyTuple_SET_ITEM(res, 2, cin_list);
    PyTuple_SET_ITEM(res, 3, cout_list);
    PyTuple_SET_ITEM(res, 4, PyFloat_FromDouble(cost_without));
    PyTuple_SET_ITEM(res, 5, PyFloat_FromDouble(cost_with));
    PyTuple_SET_ITEM(res, 6, PyFloat_FromDouble(savings_pct));
    return res;
}

static PyMethodDef Methods[] = {
    {"solve_single_battery", solve_single_battery, METH_VARARGS, "Exact wheel-graph min-cost circulation solver."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_battery_scheduling_ext",
    NULL,
    -1,
    Methods
};

PyMODINIT_FUNC PyInit__battery_scheduling_ext(void) {
    return PyModule_Create(&moduledef);
}
