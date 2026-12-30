#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <vector>
#include <cstdint>
#include <algorithm>
#include <unordered_map>

// Fast exact bitmask Branch-and-Bound for Set Cover (n <= 64 specialized + general bitset)
struct SC64 {
    std::vector<uint64_t> masks;
    std::vector<int> orig_idx; // 1-based
    int M;
    int N;
    std::vector<std::vector<int>> elem_cover;
    int best_k;
    std::vector<int> cur_sol;
    std::vector<int> best_sol;
    long long nodes;
    long long node_limit;
    bool aborted;

    bool dfs(uint64_t rem, int depth, int limit) {
        if (rem == 0ULL) {
            best_k = depth;
            best_sol = cur_sol;
            return true;
        }
        int left = limit - depth;
        if (left <= 0) return false;
        if (++nodes > node_limit) {
            aborted = true;
            return false;
        }

        int rem_cnt = __builtin_popcountll(rem);

        if (left == 1) {
            // Check if any single subset covers rem
            // Pick lowest set bit of rem and scan only subsets covering it
            int e0 = __builtin_ctzll(rem);
            for (int s : elem_cover[e0]) {
                if ((masks[s] & rem) == rem) {
                    cur_sol.push_back(orig_idx[s]);
                    best_k = depth + 1;
                    best_sol = cur_sol;
                    cur_sol.pop_back();
                    return true;
                }
            }
            return false;
        }

        // Compute max coverage among active subsets (and check if any covers all)
        int max_cov = 0;
        for (int s = 0; s < M; ++s) {
            int c = __builtin_popcountll(masks[s] & rem);
            if (c > max_cov) {
                max_cov = c;
                if (c == rem_cnt) {
                    cur_sol.push_back(orig_idx[s]);
                    best_k = depth + 1;
                    best_sol = cur_sol;
                    cur_sol.pop_back();
                    return true;
                }
            }
        }
        if (max_cov == 0 || rem_cnt > left * max_cov) return false;

        // Pick uncovered element with fewest covering subsets (MRV)
        int best_e = -1;
        int best_deg = 1000000;
        uint64_t tmp = rem;
        while (tmp) {
            int e = __builtin_ctzll(tmp);
            tmp &= tmp - 1;
            int deg = (int)elem_cover[e].size();
            if (deg < best_deg) {
                best_deg = deg;
                best_e = e;
                if (deg <= 1) break;
            }
        }
        if (best_deg == 0) return false;

        // Collect and sort candidate subsets covering best_e by decreasing coverage of rem
        const auto& cands = elem_cover[best_e];
        int nc = (int)cands.size();
        // Stack buffer for fast sorting
        std::pair<int, int> ord[256];
        std::vector<std::pair<int, int>> ord_vec;
        std::pair<int, int>* arr = ord;
        if (nc > 256) {
            ord_vec.resize(nc);
            arr = ord_vec.data();
        }
        for (int i = 0; i < nc; ++i) {
            int s = cands[i];
            arr[i] = {__builtin_popcountll(masks[s] & rem), s};
        }
        std::sort(arr, arr + nc, [](const auto& a, const auto& b) { return a.first > b.first; });

        for (int i = 0; i < nc; ++i) {
            int s = arr[i].second;
            uint64_t nrem = rem & ~masks[s];
            cur_sol.push_back(orig_idx[s]);
            if (dfs(nrem, depth + 1, limit)) {
                cur_sol.pop_back();
                return true;
            }
            cur_sol.pop_back();
            if (aborted) return false;
        }
        return false;
    }
};

static PyObject* solve_set_cover(PyObject* self, PyObject* args) {
    PyObject* prob_obj;
    long long node_limit = 5000000;
    if (!PyArg_ParseTuple(args, "O|L", &prob_obj, &node_limit)) return NULL;

    PyObject* seq = PySequence_Fast(prob_obj, "problem must be a sequence");
    if (!seq) return NULL;
    int m = (int)PySequence_Fast_GET_SIZE(seq);
    PyObject** sub_objs = PySequence_Fast_ITEMS(seq);

    // Map universe elements to 0..n-1
    std::unordered_map<long long, int> elem_map;
    std::vector<std::vector<int>> subsets(m);
    int n = 0;
    for (int i = 0; i < m; ++i) {
        PyObject* sseq = PySequence_Fast(sub_objs[i], "subset must be sequence");
        if (!sseq) { Py_DECREF(seq); return NULL; }
        Py_ssize_t sz = PySequence_Fast_GET_SIZE(sseq);
        PyObject** items = PySequence_Fast_ITEMS(sseq);
        subsets[i].reserve(sz);
        for (Py_ssize_t j = 0; j < sz; ++j) {
            long long val = PyLong_AsLongLong(items[j]);
            auto it = elem_map.find(val);
            int id;
            if (it == elem_map.end()) {
                id = n++;
                elem_map.emplace(val, id);
            } else {
                id = it->second;
            }
            subsets[i].push_back(id);
        }
        Py_DECREF(sseq);
    }
    Py_DECREF(seq);
    if (PyErr_Occurred()) return NULL;

    if (n == 0) {
        return PyList_New(0);
    }

    if (n <= 64) {
        uint64_t rem = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);
        std::vector<std::pair<uint64_t, int>> active;
        active.reserve(m);
        for (int i = 0; i < m; ++i) {
            uint64_t mask = 0ULL;
            for (int e : subsets[i]) mask |= (1ULL << e);
            if (mask) active.push_back({mask, i + 1});
        }

        std::vector<int> forced;
        // Iterative reduction: dominance + unique cover
        bool changed = true;
        while (changed && rem != 0ULL) {
            changed = false;
            // Intersect with rem & sort by decreasing popcount
            for (auto& kv : active) kv.first &= rem;
            active.erase(std::remove_if(active.begin(), active.end(),
                         [](const auto& kv) { return kv.first == 0ULL; }), active.end());
            std::sort(active.begin(), active.end(), [](const auto& a, const auto& b) {
                return __builtin_popcountll(a.first) > __builtin_popcountll(b.first);
            });
            // Remove dominated subsets
            std::vector<std::pair<uint64_t, int>> kept;
            kept.reserve(active.size());
            for (const auto& kv : active) {
                bool dom = false;
                for (const auto& prev : kept) {
                    if ((kv.first & ~prev.first) == 0ULL) {
                        dom = true;
                        break;
                    }
                }
                if (!dom) kept.push_back(kv);
            }
            if (kept.size() != active.size()) changed = true;
            active.swap(kept);

            // Check unique-cover (essential) elements
            uint64_t tmp = rem;
            while (tmp) {
                int e = __builtin_ctzll(tmp);
                tmp &= tmp - 1;
                int owner = -1;
                int cnt = 0;
                for (int i = 0; i < (int)active.size(); ++i) {
                    if ((active[i].first >> e) & 1ULL) {
                        owner = i;
                        if (++cnt > 1) break;
                    }
                }
                if (cnt == 1) {
                    forced.push_back(active[owner].second);
                    rem &= ~active[owner].first;
                    changed = true;
                    break;
                }
            }
        }

        if (rem == 0ULL) {
            PyObject* res = PyList_New(forced.size());
            for (size_t i = 0; i < forced.size(); ++i) PyList_SET_ITEM(res, i, PyLong_FromLong(forced[i]));
            return res;
        }

        // Greedy upper bound
        std::vector<int> greedy_sol;
        {
            uint64_t grem = rem;
            while (grem) {
                int best_i = -1, best_c = 0;
                for (int i = 0; i < (int)active.size(); ++i) {
                    int c = __builtin_popcountll(active[i].first & grem);
                    if (c > best_c) { best_c = c; best_i = i; }
                }
                if (best_i < 0) break;
                greedy_sol.push_back(active[best_i].second);
                grem &= ~active[best_i].first;
            }
        }

        SC64 sc;
        sc.M = (int)active.size();
        sc.N = n;
        sc.masks.resize(sc.M);
        sc.orig_idx.resize(sc.M);
        sc.elem_cover.assign(n, {});
        for (int i = 0; i < sc.M; ++i) {
            sc.masks[i] = active[i].first;
            sc.orig_idx[i] = active[i].second;
            uint64_t tmp = sc.masks[i];
            while (tmp) {
                int e = __builtin_ctzll(tmp);
                tmp &= tmp - 1;
                sc.elem_cover[e].push_back(i);
            }
        }
        sc.best_k = (int)greedy_sol.size();
        sc.best_sol = greedy_sol;
        sc.nodes = 0;
        sc.node_limit = node_limit;
        sc.aborted = false;

        // Compute lower bound: ceil(popcount(rem) / max_cov)
        int max_c = 0;
        for (int i = 0; i < sc.M; ++i) {
            int c = __builtin_popcountll(sc.masks[i] & rem);
            if (c > max_c) max_c = c;
        }
        int lb = (__builtin_popcountll(rem) + max_c - 1) / max_c;

        // Iterative deepening from lb up to best_k - 1
        for (int lim = lb; lim < sc.best_k; ++lim) {
            sc.cur_sol.clear();
            if (sc.dfs(rem, 0, lim)) {
                break;
            }
            if (sc.aborted) {
                Py_RETURN_NONE;
            }
        }

        std::vector<int> ans = forced;
        ans.insert(ans.end(), sc.best_sol.begin(), sc.best_sol.end());
        PyObject* res = PyList_New(ans.size());
        for (size_t i = 0; i < ans.size(); ++i) PyList_SET_ITEM(res, i, PyLong_FromLong(ans[i]));
        return res;
    }

    // For n > 64, return None so Python uses fast HiGHS MILP fallback
    Py_RETURN_NONE;
}

static PyMethodDef Methods[] = {
    {"solve_set_cover", solve_set_cover, METH_VARARGS, "Fast bitmask B&B set cover solver."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_set_cover_ext",
    NULL,
    -1,
    Methods
};

PyMODINIT_FUNC PyInit__set_cover_ext(void) {
    return PyModule_Create(&moduledef);
}
