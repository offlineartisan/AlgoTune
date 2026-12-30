#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

static std::vector<uint32_t> g_rank_packed;
static uint32_t g_gen = 0;

static PyObject* py_solve_stable_matching(PyObject* self, PyObject* arg) {
    if (!PyDict_Check(arg)) {
        PyErr_SetString(PyExc_TypeError, "problem must be a dict");
        return nullptr;
    }
    PyObject* prop_raw = PyDict_GetItemString(arg, "proposer_prefs");
    PyObject* recv_raw = PyDict_GetItemString(arg, "receiver_prefs");
    if (!prop_raw || !recv_raw) {
        PyErr_SetString(PyExc_KeyError, "missing proposer_prefs or receiver_prefs");
        return nullptr;
    }

    int n = 0;
    std::vector<PyObject*> prop_lists;
    std::vector<PyObject*> recv_lists;
    std::vector<PyObject*> owned_refs;

    auto extract_lists = [&](PyObject* raw, std::vector<PyObject*>& out) -> bool {
        if (PyDict_Check(raw)) {
            int sz = (int)PyDict_Size(raw);
            if (n == 0) n = sz;
            out.assign(sz, nullptr);
            PyObject *k, *v;
            Py_ssize_t pos = 0;
            while (PyDict_Next(raw, &pos, &k, &v)) {
                long idx = PyLong_AsLong(k);
                if (idx < 0 || idx >= sz) return false;
                if (PyList_Check(v)) {
                    out[idx] = v;
                } else {
                    PyObject* f = PySequence_Fast(v, "pref must be sequence");
                    if (!f) return false;
                    owned_refs.push_back(f);
                    out[idx] = f;
                }
            }
            return true;
        } else {
            PyObject* f = PySequence_Fast(raw, "prefs must be sequence");
            if (!f) return false;
            owned_refs.push_back(f);
            int sz = (int)PySequence_Fast_GET_SIZE(f);
            if (n == 0) n = sz;
            out.resize(sz);
            PyObject** items = PySequence_Fast_ITEMS(f);
            for (int i = 0; i < sz; ++i) {
                if (PyList_Check(items[i])) {
                    out[i] = items[i];
                } else {
                    PyObject* fi = PySequence_Fast(items[i], "pref must be sequence");
                    if (!fi) return false;
                    owned_refs.push_back(fi);
                    out[i] = fi;
                }
            }
            return true;
        }
    };

    if (!extract_lists(prop_raw, prop_lists) || !extract_lists(recv_raw, recv_lists)) {
        for (PyObject* o : owned_refs) Py_DECREF(o);
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid preferences");
        return nullptr;
    }

    if (n == 0) {
        for (PyObject* o : owned_refs) Py_DECREF(o);
        PyObject* d = PyDict_New();
        PyDict_SetItemString(d, "matching", PyList_New(0));
        return d;
    }

    std::vector<int> next_prop(n, 0);
    std::vector<int> recv_match(n, -1);
    std::vector<int> recv_match_rank(n, -1);

    if (n < 65535) {
        size_t need = (size_t)n * (size_t)n;
        if (g_rank_packed.size() < need) {
            g_rank_packed.assign(need, 0U);
            g_gen = 0;
        }
        ++g_gen;
        if (g_gen >= 65535U) {
            std::memset(g_rank_packed.data(), 0, g_rank_packed.size() * sizeof(uint32_t));
            g_gen = 1;
        }
        const uint32_t gen_tag = g_gen << 16;
        uint32_t* __restrict__ rank_base = g_rank_packed.data();

        for (int start_p = 0; start_p < n; ++start_p) {
            int p = start_p;
            while (p != -1) {
                PyObject* plist = prop_lists[p];
                PyObject* r_obj = PyList_Check(plist)
                    ? PyList_GET_ITEM(plist, next_prop[p]++)
                    : PySequence_Fast_GET_ITEM(plist, next_prop[p]++);
                int r = (int)PyLong_AsLong(r_obj);
                int cur = recv_match[r];
                if (cur == -1) {
                    recv_match[r] = p;
                    p = -1;
                } else {
                    int cur_rk = recv_match_rank[r];
                    uint32_t* __restrict__ rrow = rank_base + (size_t)r * (size_t)n;
                    if (cur_rk == -1) {
                        PyObject* rlist = recv_lists[r];
                        PyObject** ritems = PyList_Check(rlist)
                            ? ((PyListObject*)rlist)->ob_item
                            : PySequence_Fast_ITEMS(rlist);
                        int pos = 0;
                        while (true) {
                            int q = (int)PyLong_AsLong(ritems[pos]);
                            rrow[q] = gen_tag | (uint32_t)pos;
                            if (q == p) {
                                recv_match[r] = p;
                                recv_match_rank[r] = pos;
                                p = cur;
                                break;
                            }
                            if (q == cur) {
                                recv_match_rank[r] = pos;
                                break;
                            }
                            ++pos;
                        }
                    } else {
                        uint32_t entry = rrow[p];
                        if ((entry & 0xFFFF0000U) == gen_tag) {
                            int p_rk = (int)(entry & 0xFFFFU);
                            if (p_rk < cur_rk) {
                                recv_match[r] = p;
                                recv_match_rank[r] = p_rk;
                                p = cur;
                            }
                        }
                    }
                }
            }
        }
    } else {
        std::vector<int> rank_mat((size_t)n * (size_t)n, -1);
        for (int start_p = 0; start_p < n; ++start_p) {
            int p = start_p;
            while (p != -1) {
                PyObject* plist = prop_lists[p];
                PyObject* r_obj = PySequence_Fast_GET_ITEM(plist, next_prop[p]++);
                int r = (int)PyLong_AsLong(r_obj);
                int cur = recv_match[r];
                if (cur == -1) {
                    recv_match[r] = p;
                    p = -1;
                } else {
                    int cur_rk = recv_match_rank[r];
                    int* rrow = &rank_mat[(size_t)r * (size_t)n];
                    if (cur_rk == -1) {
                        PyObject** ritems = PySequence_Fast_ITEMS(recv_lists[r]);
                        int pos = 0;
                        while (true) {
                            int q = (int)PyLong_AsLong(ritems[pos]);
                            rrow[q] = pos;
                            if (q == p) {
                                recv_match[r] = p;
                                recv_match_rank[r] = pos;
                                p = cur;
                                break;
                            }
                            if (q == cur) {
                                recv_match_rank[r] = pos;
                                break;
                            }
                            ++pos;
                        }
                    } else {
                        int p_rk = rrow[p];
                        if (p_rk != -1 && p_rk < cur_rk) {
                            recv_match[r] = p;
                            recv_match_rank[r] = p_rk;
                            p = cur;
                        }
                    }
                }
            }
        }
    }

    for (PyObject* o : owned_refs) Py_DECREF(o);

    std::vector<int> matching(n);
    for (int r = 0; r < n; ++r) {
        matching[recv_match[r]] = r;
    }

    PyObject* mlist = PyList_New(n);
    for (int p = 0; p < n; ++p) {
        PyList_SET_ITEM(mlist, p, PyLong_FromLong(matching[p]));
    }
    PyObject* out = PyDict_New();
    PyDict_SetItemString(out, "matching", mlist);
    Py_DECREF(mlist);
    return out;
}

static PyMethodDef Methods[] = {
    {"solve_stable_matching", py_solve_stable_matching, METH_O, "Fast lazy-scan Gale-Shapley"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef mod = {
    PyModuleDef_HEAD_INIT, "_stable_matching", nullptr, -1, Methods
};

} // namespace

PyMODINIT_FUNC PyInit__stable_matching(void) {
    return PyModule_Create(&mod);
}
