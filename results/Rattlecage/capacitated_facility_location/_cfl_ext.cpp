#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <vector>
#include <cmath>
#include <limits>
#include <algorithm>
#include <numeric>
#include <cstdint>

struct CustomerOrder {
    int idx;
    double demand;
    double regret;
};

struct SubsetGAP {
    int k; // number of open facilities
    int nc;
    const double* costs; // k x nc (row-major by open facility index)
    const double* demands;
    const double* caps;
    std::vector<int> order;
    std::vector<double> suffix_min;
    std::vector<int> cur_assign;
    std::vector<int> best_assign;
    std::vector<double> rem_cap;
    std::vector<int> best_fac_for_c; // ordered facilities per customer (k per customer)
    double best_trans_cost;
    int64_t nodes;
    int64_t max_nodes;
    bool aborted;

    void dfs(int pos, double cur_cost) {
        if (aborted) return;
        if (cur_cost + suffix_min[pos] >= best_trans_cost - 1e-12) return;
        if (pos == nc) {
            best_trans_cost = cur_cost;
            best_assign = cur_assign;
            return;
        }
        if (++nodes > max_nodes) {
            aborted = true;
            return;
        }
        int c = order[pos];
        double d = demands[c];
        const int* fac_list = &best_fac_for_c[pos * k];
        for (int t = 0; t < k; ++t) {
            int f = fac_list[t];
            if (rem_cap[f] + 1e-9 >= d) {
                double nc_cost = cur_cost + costs[f * nc + c];
                if (nc_cost + suffix_min[pos + 1] < best_trans_cost - 1e-12) {
                    rem_cap[f] -= d;
                    cur_assign[c] = f;
                    dfs(pos + 1, nc_cost);
                    rem_cap[f] += d;
                    if (aborted) return;
                }
            }
        }
    }
};

static inline bool read_1d_list(PyObject* obj, std::vector<double>& out) {
    PyObject* seq = PySequence_Fast(obj, "expected sequence");
    if (!seq) return false;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    PyObject** items = PySequence_Fast_ITEMS(seq);
    out.resize(n);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* it = items[i];
        if (PyFloat_CheckExact(it)) {
            out[i] = PyFloat_AS_DOUBLE(it);
        } else {
            double v = PyFloat_AsDouble(it);
            if (v == -1.0 && PyErr_Occurred()) {
                Py_DECREF(seq);
                return false;
            }
            out[i] = v;
        }
    }
    Py_DECREF(seq);
    return true;
}

static PyObject* solve_cfl(PyObject* self, PyObject* args) {
    PyObject *fc_obj, *cap_obj, *dem_obj, *tc_obj;
    if (!PyArg_ParseTuple(args, "OOOO", &fc_obj, &cap_obj, &dem_obj, &tc_obj)) {
        return nullptr;
    }

    std::vector<double> fc, cap, dem;
    if (!read_1d_list(fc_obj, fc) || !read_1d_list(cap_obj, cap) || !read_1d_list(dem_obj, dem)) {
        return nullptr;
    }
    int nf = (int)fc.size();
    int nc = (int)dem.size();
    if (nf == 0 || nc == 0 || nf > 20) {
        Py_RETURN_NONE; // fallback to HiGHS
    }

    // Read 2D transportation_costs (nf x nc)
    std::vector<double> tc((size_t)nf * nc);
    PyObject* rows = PySequence_Fast(tc_obj, "expected 2d sequence");
    if (!rows) return nullptr;
    if (PySequence_Fast_GET_SIZE(rows) != nf) {
        Py_DECREF(rows);
        Py_RETURN_NONE;
    }
    PyObject** row_items = PySequence_Fast_ITEMS(rows);
    for (int i = 0; i < nf; ++i) {
        PyObject* row = PySequence_Fast(row_items[i], "expected row sequence");
        if (!row) { Py_DECREF(rows); return nullptr; }
        if (PySequence_Fast_GET_SIZE(row) != nc) {
            Py_DECREF(row); Py_DECREF(rows);
            Py_RETURN_NONE;
        }
        PyObject** cells = PySequence_Fast_ITEMS(row);
        double* dst = &tc[(size_t)i * nc];
        for (int j = 0; j < nc; ++j) {
            PyObject* it = cells[j];
            if (PyFloat_CheckExact(it)) {
                dst[j] = PyFloat_AS_DOUBLE(it);
            } else {
                double v = PyFloat_AsDouble(it);
                if (v == -1.0 && PyErr_Occurred()) {
                    Py_DECREF(row); Py_DECREF(rows);
                    return nullptr;
                }
                dst[j] = v;
            }
        }
        Py_DECREF(row);
    }
    Py_DECREF(rows);

    double total_dem = 0.0;
    for (int j = 0; j < nc; ++j) total_dem += dem[j];

    double best_obj = std::numeric_limits<double>::infinity();
    uint32_t best_mask = 0;
    std::vector<int> best_assign(nc, -1);

    std::vector<int> open_facs;
    open_facs.reserve(nf);
    std::vector<int> cur_assign(nc);
    std::vector<double> loads(nf);
    std::vector<double> sub_costs;
    std::vector<double> sub_caps;

    // Precompute subsets sorted by fixed cost (helps prune faster)
    uint32_t total_masks = 1u << nf;
    std::vector<std::pair<double, uint32_t>> masks;
    masks.reserve(total_masks - 1);
    for (uint32_t mask = 1; mask < total_masks; ++mask) {
        double sum_cap = 0.0;
        double open_cost = 0.0;
        for (int i = 0; i < nf; ++i) {
            if (mask & (1u << i)) {
                sum_cap += cap[i];
                open_cost += fc[i];
            }
        }
        if (sum_cap + 1e-9 >= total_dem) {
            masks.emplace_back(open_cost, mask);
        }
    }
    std::sort(masks.begin(), masks.end());

    bool need_fallback = false;

    for (const auto& mp : masks) {
        double open_cost = mp.first;
        uint32_t mask = mp.second;
        if (open_cost >= best_obj - 1e-12) break;

        open_facs.clear();
        for (int i = 0; i < nf; ++i) {
            if (mask & (1u << i)) open_facs.push_back(i);
        }
        int k = (int)open_facs.size();

        if (k == 1) {
            int f = open_facs[0];
            // Single facility already passed sum_cap >= total_dem
            double trans = 0.0;
            const double* row = &tc[(size_t)f * nc];
            for (int j = 0; j < nc; ++j) trans += row[j];
            double obj = open_cost + trans;
            if (obj < best_obj) {
                best_obj = obj;
                best_mask = mask;
                std::fill(best_assign.begin(), best_assign.end(), f);
            }
            continue;
        }

        // Greedy min-cost assignment lower bound
        for (int t = 0; t < k; ++t) loads[t] = 0.0;
        double trans_lb = 0.0;
        for (int j = 0; j < nc; ++j) {
            int best_t = 0;
            double best_c = tc[(size_t)open_facs[0] * nc + j];
            for (int t = 1; t < k; ++t) {
                double c = tc[(size_t)open_facs[t] * nc + j];
                if (c < best_c) {
                    best_c = c;
                    best_t = t;
                }
            }
            cur_assign[j] = best_t;
            loads[best_t] += dem[j];
            trans_lb += best_c;
        }

        if (open_cost + trans_lb >= best_obj - 1e-12) {
            continue; // Pruned!
        }

        bool feasible = true;
        for (int t = 0; t < k; ++t) {
            if (loads[t] > cap[open_facs[t]] + 1e-9) {
                feasible = false;
                break;
            }
        }

        if (feasible) {
            best_obj = open_cost + trans_lb;
            best_mask = mask;
            for (int j = 0; j < nc; ++j) {
                best_assign[j] = open_facs[cur_assign[j]];
            }
            continue;
        }

        // Infeasible greedy: solve exact GAP for this subset via B&B
        sub_costs.resize((size_t)k * nc);
        sub_caps.resize(k);
        for (int t = 0; t < k; ++t) {
            int f = open_facs[t];
            sub_caps[t] = cap[f];
            std::copy(&tc[(size_t)f * nc], &tc[(size_t)(f + 1) * nc], &sub_costs[(size_t)t * nc]);
        }

        // Order customers by regret (second_best - first_best) descending, then demand descending
        std::vector<CustomerOrder> co(nc);
        for (int j = 0; j < nc; ++j) {
            double c1 = std::numeric_limits<double>::infinity();
            double c2 = std::numeric_limits<double>::infinity();
            for (int t = 0; t < k; ++t) {
                double v = sub_costs[(size_t)t * nc + j];
                if (v < c1) { c2 = c1; c1 = v; }
                else if (v < c2) { c2 = v; }
            }
            co[j] = {j, dem[j], c2 - c1};
        }
        std::sort(co.begin(), co.end(), [](const CustomerOrder& a, const CustomerOrder& b) {
            if (a.regret != b.regret) return a.regret > b.regret;
            return a.demand > b.demand;
        });

        SubsetGAP gap;
        gap.k = k;
        gap.nc = nc;
        gap.costs = sub_costs.data();
        gap.demands = dem.data();
        gap.caps = sub_caps.data();
        gap.order.resize(nc);
        gap.suffix_min.assign(nc + 1, 0.0);
        gap.cur_assign.assign(nc, -1);
        gap.best_assign.clear();
        gap.rem_cap = sub_caps;
        gap.best_fac_for_c.resize((size_t)nc * k);
        gap.best_trans_cost = best_obj - open_cost;
        gap.nodes = 0;
        gap.max_nodes = 200000;
        gap.aborted = false;

        for (int pos = 0; pos < nc; ++pos) {
            int c = co[pos].idx;
            gap.order[pos] = c;
            int* fl = &gap.best_fac_for_c[(size_t)pos * k];
            for (int t = 0; t < k; ++t) fl[t] = t;
            std::sort(fl, fl + k, [&](int a, int b) {
                return sub_costs[(size_t)a * nc + c] < sub_costs[(size_t)b * nc + c];
            });
        }
        for (int pos = nc - 1; pos >= 0; --pos) {
            int c = gap.order[pos];
            int f0 = gap.best_fac_for_c[(size_t)pos * k];
            gap.suffix_min[pos] = gap.suffix_min[pos + 1] + sub_costs[(size_t)f0 * nc + c];
        }

        // Quick greedy repair heuristic to tighten UB before DFS
        {
            std::vector<double> rcap = sub_caps;
            std::vector<int> h_assign(nc, -1);
            double h_cost = 0.0;
            bool ok = true;
            for (int pos = 0; pos < nc; ++pos) {
                int c = gap.order[pos];
                int* fl = &gap.best_fac_for_c[(size_t)pos * k];
                int chosen = -1;
                for (int t = 0; t < k; ++t) {
                    if (rcap[fl[t]] + 1e-9 >= dem[c]) {
                        chosen = fl[t];
                        break;
                    }
                }
                if (chosen < 0) { ok = false; break; }
                rcap[chosen] -= dem[c];
                h_assign[c] = chosen;
                h_cost += sub_costs[(size_t)chosen * nc + c];
            }
            if (ok && h_cost < gap.best_trans_cost) {
                gap.best_trans_cost = h_cost;
                gap.best_assign = h_assign;
            }
        }

        gap.dfs(0, 0.0);
        if (gap.aborted) {
            need_fallback = true;
            break;
        }
        if (!gap.best_assign.empty() && open_cost + gap.best_trans_cost < best_obj) {
            best_obj = open_cost + gap.best_trans_cost;
            best_mask = mask;
            for (int j = 0; j < nc; ++j) {
                best_assign[j] = open_facs[gap.best_assign[j]];
            }
        }
    }

    if (need_fallback || best_mask == 0) {
        Py_RETURN_NONE;
    }

    // Build output dict
    PyObject* status_list = PyList_New(nf);
    for (int i = 0; i < nf; ++i) {
        PyObject* b = (best_mask & (1u << i)) ? Py_True : Py_False;
        Py_INCREF(b);
        PyList_SET_ITEM(status_list, i, b);
    }

    PyObject* assign_list = PyList_New(nf);
    PyObject* zero_f = PyFloat_FromDouble(0.0);
    PyObject* one_f = PyFloat_FromDouble(1.0);
    for (int i = 0; i < nf; ++i) {
        PyObject* row = PyList_New(nc);
        for (int j = 0; j < nc; ++j) {
            PyObject* v = (best_assign[j] == i) ? one_f : zero_f;
            Py_INCREF(v);
            PyList_SET_ITEM(row, j, v);
        }
        PyList_SET_ITEM(assign_list, i, row);
    }
    Py_DECREF(zero_f);
    Py_DECREF(one_f);

    PyObject* res = PyDict_New();
    PyObject* obj_py = PyFloat_FromDouble(best_obj);
    PyDict_SetItemString(res, "objective_value", obj_py);
    PyDict_SetItemString(res, "facility_status", status_list);
    PyDict_SetItemString(res, "assignments", assign_list);
    Py_DECREF(obj_py);
    Py_DECREF(status_list);
    Py_DECREF(assign_list);
    return res;
}

static PyMethodDef methods[] = {
    {"solve_cfl", solve_cfl, METH_VARARGS, "Solve CFLP in C++"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_cfl_ext", nullptr, -1, methods
};

PyMODINIT_FUNC PyInit__cfl_ext(void) {
    return PyModule_Create(&moduledef);
}
