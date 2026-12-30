#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

struct BitSet256 {
    uint64_t w[4];
    inline void clear() { w[0] = w[1] = w[2] = w[3] = 0ULL; }
    inline void set(int i) { w[i >> 6] |= (1ULL << (i & 63)); }
    inline void reset(int i) { w[i >> 6] &= ~(1ULL << (i & 63)); }
    inline bool test(int i) const { return (w[i >> 6] >> (i & 63)) & 1ULL; }
    inline void and_not(const BitSet256& o) {
        w[0] &= ~o.w[0]; w[1] &= ~o.w[1]; w[2] &= ~o.w[2]; w[3] &= ~o.w[3];
    }
};

struct GainBnB {
    int n;
    int M;
    int W; // <= 4
    uint64_t masks[256];
    int orig_idx[256];
    BitSet256 confl[256];
    int cdeg[256];
    std::vector<std::vector<int>> cliques;

    int best_gain;
    int best_len;
    int best_chosen[256];
    int cur_chosen[256];
    long long nodes;
    long long max_nodes;
    bool aborted;

    void dfs(uint64_t covered, int cur_gain, int depth, BitSet256 avail) {
        if (aborted) return;
        if (++nodes > max_nodes) { aborted = true; return; }

        int act[256];
        int gains[256];
        int sizes[256];
        int na = 0;
        uint64_t coverable = 0ULL;
        int sum_gains = 0;
        BitSet256 useful;
        useful.clear();

        // Extract useful sets directly from stack bitset
        uint64_t uncov = ~covered;
        for (int word = 0; word < W; ++word) {
            uint64_t bits = avail.w[word];
            while (bits) {
                int b = __builtin_ctzll(bits);
                bits &= bits - 1;
                int j = (word << 6) | b;
                uint64_t nm = masks[j] & uncov;
                int s = __builtin_popcountll(nm);
                if (s >= 2) {
                    act[na] = j;
                    sizes[na] = s;
                    gains[na] = s - 1;
                    ++na;
                    coverable |= nm;
                    sum_gains += (s - 1);
                    useful.w[word] |= (1ULL << b);
                }
            }
        }

        if (na == 0) {
            if (cur_gain > best_gain) {
                best_gain = cur_gain;
                best_len = depth;
                std::memcpy(best_chosen, cur_chosen, (size_t)depth * sizeof(int));
            }
            return;
        }

        if (cur_gain + sum_gains <= best_gain) return;

        // Fast counting-sort / bucket bound on sizes (sizes are in 2..64, mostly 2..5!)
        int R = __builtin_popcountll(coverable);
        int size_cnt[65] = {0};
        int max_s = 0;
        int best_j = -1, best_mg = -1, best_cd = -1;
        for (int i = 0; i < na; ++i) {
            int s = sizes[i];
            size_cnt[s]++;
            if (s > max_s) max_s = s;
            // Branching heuristic: highest marginal gain, tie-break highest conflict degree (fail-first)
            int mg = gains[i];
            int cd = cdeg[act[i]];
            if (mg > best_mg || (mg == best_mg && cd > best_cd)) {
                best_mg = mg;
                best_cd = cd;
                best_j = act[i];
            }
        }

        // Exact top-t object-coverage upper bound in O(max_s) (~5 iterations!)
        int ub_top = 0;
        int acc_s = 0;
        int acc_t = 0;
        for (int s = max_s; s >= 2; --s) {
            int cnt = size_cnt[s];
            if (!cnt) continue;
            int need = R - acc_s;
            if (need <= 0) break;
            int take = (cnt * s <= need) ? cnt : ((need + s - 1) / s);
            acc_s += take * s;
            acc_t += take;
            int cov = (acc_s < R) ? acc_s : R;
            int g = cov - acc_t;
            if (g > ub_top) ub_top = g;
            if (acc_s >= R) break;
        }
        if (cur_gain + ub_top <= best_gain) return;

        // Conflict clique reduction of sum_gains (zero heap alloc!)
        if (!cliques.empty()) {
            int gain_by_id[256];
            for (int i = 0; i < na; ++i) gain_by_id[act[i]] = gains[i];
            BitSet256 used;
            used.clear();
            int reduced = sum_gains;
            for (const auto& clq : cliques) {
                int c_sum = 0, c_max = 0, c_cnt = 0;
                int tmp[16];
                for (int id : clq) {
                    if (useful.test(id) && !used.test(id)) {
                        int g = gain_by_id[id];
                        c_sum += g;
                        if (g > c_max) c_max = g;
                        if (c_cnt < 16) tmp[c_cnt++] = id;
                    }
                }
                if (c_cnt >= 2) {
                    reduced -= (c_sum - c_max);
                    if (cur_gain + reduced <= best_gain) return;
                    for (int k = 0; k < c_cnt; ++k) used.set(tmp[k]);
                }
            }
        }

        // Branch 1: Include best_j (zero heap alloc!)
        BitSet256 next_inc = useful;
        next_inc.reset(best_j);
        next_inc.and_not(confl[best_j]);
        cur_chosen[depth] = best_j;
        dfs(covered | masks[best_j], cur_gain + best_mg, depth + 1, next_inc);

        // Branch 2: Exclude best_j
        useful.reset(best_j);
        dfs(covered, cur_gain, depth, useful);
    }
};

static PyObject* py_solve_setcover(PyObject* self, PyObject* args) {
    int n = 0;
    PyObject* sets_obj = nullptr;
    PyObject* confl_obj = nullptr;
    if (!PyArg_ParseTuple(args, "iOO", &n, &sets_obj, &confl_obj)) return nullptr;

    if (n <= 0) return PyList_New(0);
    if (n > 64) Py_RETURN_NONE;

    PyObject* sets_seq = PySequence_Fast(sets_obj, "sets");
    PyObject* confl_seq = PySequence_Fast(confl_obj, "conflicts");
    if (!sets_seq || !confl_seq) {
        Py_XDECREF(sets_seq); Py_XDECREF(confl_seq);
        return nullptr;
    }

    int num_sets = (int)PySequence_Fast_GET_SIZE(sets_seq);
    PyObject** set_items = PySequence_Fast_ITEMS(sets_seq);
    std::vector<uint64_t> set_masks(num_sets, 0ULL);
    for (int i = 0; i < num_sets; ++i) {
        PyObject* s = PySequence_Fast(set_items[i], "set");
        if (!s) { Py_DECREF(sets_seq); Py_DECREF(confl_seq); return nullptr; }
        Py_ssize_t sz = PySequence_Fast_GET_SIZE(s);
        PyObject** elems = PySequence_Fast_ITEMS(s);
        uint64_t m = 0ULL;
        for (Py_ssize_t k = 0; k < sz; ++k) {
            int el = (int)PyLong_AsLong(elems[k]);
            if (el >= 0 && el < n) m |= (1ULL << el);
        }
        set_masks[i] = m;
        Py_DECREF(s);
    }

    int num_confl = (int)PySequence_Fast_GET_SIZE(confl_seq);
    PyObject** confl_items = PySequence_Fast_ITEMS(confl_seq);
    std::vector<uint8_t> in_conflict(num_sets, 0);
    std::vector<std::vector<int>> raw_confl(num_confl);
    for (int c = 0; c < num_confl; ++c) {
        PyObject* cf = PySequence_Fast(confl_items[c], "conflict");
        if (!cf) { Py_DECREF(sets_seq); Py_DECREF(confl_seq); return nullptr; }
        Py_ssize_t sz = PySequence_Fast_GET_SIZE(cf);
        PyObject** elems = PySequence_Fast_ITEMS(cf);
        raw_confl[c].reserve(sz);
        for (Py_ssize_t k = 0; k < sz; ++k) {
            int sid = (int)PyLong_AsLong(elems[k]);
            if (sid >= 0 && sid < num_sets) {
                raw_confl[c].push_back(sid);
                if (sz >= 2) in_conflict[sid] = 1;
            }
        }
        Py_DECREF(cf);
    }
    Py_DECREF(sets_seq);
    Py_DECREF(confl_seq);

    int singleton_idx[64];
    for (int i = 0; i < n; ++i) singleton_idx[i] = -1;
    for (int i = 0; i < num_sets; ++i) {
        if (!in_conflict[i] && __builtin_popcountll(set_masks[i]) == 1) {
            int obj = __builtin_ctzll(set_masks[i]);
            if (singleton_idx[obj] == -1) singleton_idx[obj] = i;
        }
    }
    for (int obj = 0; obj < n; ++obj) {
        if (singleton_idx[obj] == -1) Py_RETURN_NONE;
    }

    std::vector<int> orig_to_new(num_sets, -1);
    GainBnB solver;
    solver.n = n;
    solver.M = 0;
    for (int i = 0; i < num_sets; ++i) {
        if (__builtin_popcountll(set_masks[i]) >= 2) {
            if (solver.M >= 256) Py_RETURN_NONE;
            orig_to_new[i] = solver.M;
            solver.masks[solver.M] = set_masks[i];
            solver.orig_idx[solver.M] = i;
            solver.confl[solver.M].clear();
            solver.cdeg[solver.M] = 0;
            solver.M++;
        }
    }
    int M = solver.M;
    solver.W = (M + 63) / 64;

    if (M == 0) {
        PyObject* out = PyList_New(n);
        for (int i = 0; i < n; ++i) PyList_SET_ITEM(out, i, PyLong_FromLong(singleton_idx[i]));
        return out;
    }

    for (const auto& cf : raw_confl) {
        std::vector<int> remapped;
        for (int sid : cf) {
            int nid = orig_to_new[sid];
            if (nid != -1) remapped.push_back(nid);
        }
        if (remapped.size() >= 2) {
            std::sort(remapped.begin(), remapped.end());
            remapped.erase(std::unique(remapped.begin(), remapped.end()), remapped.end());
            if (remapped.size() >= 2) {
                for (int a : remapped) {
                    for (int b : remapped) {
                        if (a != b) solver.confl[a].set(b);
                    }
                }
                solver.cliques.push_back(std::move(remapped));
            }
        }
    }
    std::sort(solver.cliques.begin(), solver.cliques.end(), [](const auto& a, const auto& b) {
        return a.size() > b.size();
    });
    for (int i = 0; i < M; ++i) {
        int d = 0;
        for (int w = 0; w < solver.W; ++w) d += __builtin_popcountll(solver.confl[i].w[w]);
        solver.cdeg[i] = d;
    }

    // Dominance elimination
    BitSet256 init_avail;
    init_avail.clear();
    for (int i = 0; i < M; ++i) init_avail.set(i);

    for (int i = 0; i < M; ++i) {
        if (!init_avail.test(i)) continue;
        for (int j = 0; j < M; ++j) {
            if (i == j || !init_avail.test(j)) continue;
            if ((solver.masks[i] & solver.masks[j]) == solver.masks[i]) {
                bool c_sub = true, c_eq = true;
                for (int w = 0; w < solver.W; ++w) {
                    uint64_t wi = solver.confl[i].w[w];
                    uint64_t wj = solver.confl[j].w[w];
                    if (w == (j >> 6)) wi &= ~(1ULL << (j & 63));
                    if (w == (i >> 6)) wj &= ~(1ULL << (i & 63));
                    if (wj & ~wi) { c_sub = false; break; }
                    if (wj != wi) c_eq = false;
                }
                if (c_sub && (solver.masks[i] != solver.masks[j] || !c_eq || j < i)) {
                    init_avail.reset(i);
                    break;
                }
            }
        }
    }

    // Greedy warm start
    solver.best_gain = 0;
    solver.best_len = 0;
    {
        uint64_t cov = 0ULL;
        BitSet256 rem = init_avail;
        int g = 0;
        while (true) {
            int best_j = -1, best_mg = 0, best_cd = 1e9;
            for (int w = 0; w < solver.W; ++w) {
                uint64_t bits = rem.w[w];
                while (bits) {
                    int b = __builtin_ctzll(bits);
                    bits &= bits - 1;
                    int j = (w << 6) | b;
                    int mg = __builtin_popcountll(solver.masks[j] & ~cov) - 1;
                    if (mg > best_mg || (mg == best_mg && mg > 0 && solver.cdeg[j] < best_cd)) {
                        best_mg = mg; best_j = j; best_cd = solver.cdeg[j];
                    }
                }
            }
            if (best_j == -1) break;
            solver.best_chosen[solver.best_len++] = best_j;
            cov |= solver.masks[best_j];
            g += best_mg;
            rem.reset(best_j);
            rem.and_not(solver.confl[best_j]);
        }
        solver.best_gain = g;
    }

    solver.nodes = 0;
    solver.max_nodes = 2000000;
    solver.aborted = false;
    solver.dfs(0ULL, 0, 0, init_avail);

    if (solver.aborted) Py_RETURN_NONE;

    std::vector<int> result;
    uint64_t cov = 0ULL;
    for (int k = 0; k < solver.best_len; ++k) {
        int j = solver.best_chosen[k];
        result.push_back(solver.orig_idx[j]);
        cov |= solver.masks[j];
    }
    for (int obj = 0; obj < n; ++obj) {
        if (!((cov >> obj) & 1ULL)) result.push_back(singleton_idx[obj]);
    }

    PyObject* out = PyList_New((Py_ssize_t)result.size());
    for (size_t i = 0; i < result.size(); ++i) {
        PyList_SET_ITEM(out, (Py_ssize_t)i, PyLong_FromLong(result[i]));
    }
    return out;
}

static PyMethodDef Methods[] = {
    {"solve_setcover", py_solve_setcover, METH_VARARGS, "Zero-alloc bitset B&B for set cover with conflicts"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef mod = {
    PyModuleDef_HEAD_INIT, "_setcover", nullptr, -1, Methods
};

} // namespace

PyMODINIT_FUNC PyInit__setcover(void) {
    return PyModule_Create(&mod);
}
