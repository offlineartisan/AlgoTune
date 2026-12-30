#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <cstdint>
#include <vector>

static PyObject *py_solve_cis(PyObject *self, PyObject *args) {
    int num_nodes, n;
    if (!PyArg_ParseTuple(args, "ii", &num_nodes, &n)) {
        return NULL;
    }
    if (n <= 0 || num_nodes <= 0) {
        return PyList_New(0);
    }

    // Compute powers: powers[k] = num_nodes^(n-1-k)
    std::vector<int64_t> powers(n, 1);
    for (int k = n - 2; k >= 0; --k) {
        powers[k] = powers[k + 1] * num_nodes;
    }
    int64_t N = powers[0] * num_nodes;

    int mod = num_nodes - 2;
    std::vector<int64_t> score_by_rem;
    if (mod > 0) {
        // DP to count how many v in [1..n-1]^n give sum_k (2*v[k]*powers[k]) % mod == r
        std::vector<int64_t> cnt(mod, 0), next_cnt(mod, 0);
        cnt[0] = 1;
        for (int k = 0; k < n; ++k) {
            std::fill(next_cnt.begin(), next_cnt.end(), 0);
            int32_t mult_i32 = (int32_t)powers[k];
            for (int v = 1; v < n; ++v) {
                int shift = (int)(((int64_t)(2 * v) * mult_i32) % mod);
                if (shift < 0) shift += mod;
                for (int r = 0; r < mod; ++r) {
                    if (cnt[r]) {
                        int nr = r + shift;
                        if (nr >= mod) nr -= mod;
                        next_cnt[nr] += cnt[r];
                    }
                }
            }
            cnt.swap(next_cnt);
        }
        score_by_rem.assign(mod, 0);
        for (int b = 0; b < mod; ++b) {
            int64_t s = 0;
            for (int r = 0; r < mod; ++r) {
                if (cnt[r]) {
                    int val = b + r;
                    if (val >= mod) val -= mod;
                    s += cnt[r] * val;
                }
            }
            score_by_rem[b] = s;
        }
    }

    // Bucket vertices by score (at most mod distinct remainders!)
    int clip_max = num_nodes - 3;
    std::vector<int> rem_order;
    std::vector<std::vector<int32_t>> buckets;
    if (mod > 0) {
        buckets.resize(mod);
        for (int r = 0; r < mod; ++r) buckets[r].reserve((size_t)(N / mod + 16));
        std::vector<int> mult_mod(n);
        for (int k = 0; k < n; ++k) {
            int mm = (int)(((int32_t)powers[k]) % mod);
            if (mm < 0) mm += mod;
            mult_mod[k] = mm;
        }
        // Incrementally iterate through all N tuples in lexicographic order
        std::vector<int> coords(n, 0);
        for (int64_t idx = 0; idx < N; ++idx) {
            int base_rem = 0;
            for (int k = 0; k < n; ++k) {
                int c = coords[k] > clip_max ? clip_max : coords[k];
                base_rem += (1 + c) * mult_mod[k];
            }
            base_rem %= mod;
            if (base_rem < 0) base_rem += mod;
            buckets[base_rem].push_back((int32_t)idx);

            for (int k = n - 1; k >= 0; --k) {
                if (++coords[k] < num_nodes) break;
                coords[k] = 0;
            }
        }
        // Order distinct score values descending; vertices with SAME score must be processed in ascending idx!
        // Group remainders that happen to have the exact same score_by_rem
        std::vector<int64_t> uniq_scores = score_by_rem;
        std::sort(uniq_scores.begin(), uniq_scores.end(), std::greater<int64_t>());
        uniq_scores.erase(std::unique(uniq_scores.begin(), uniq_scores.end()), uniq_scores.end());

        // Precompute shifts for blocking: 3^n
        int64_t num_shifts = 1;
        for (int k = 0; k < n; ++k) num_shifts *= 3;
        std::vector<int8_t> blocked((size_t)N, 0);
        std::vector<int32_t> selected;
        selected.reserve(256);

        // Helper to block all 3^n neighbors of idx
        std::vector<int> c_cur(n);
        std::vector<int> adj_vals(3 * n);

        auto block_neighbors = [&](int32_t best_idx) {
            int64_t tmp = best_idx;
            for (int k = n - 1; k >= 0; --k) {
                int c = (int)(tmp % num_nodes);
                tmp /= num_nodes;
                adj_vals[3 * k + 0] = (c == 0 ? num_nodes - 1 : c - 1) * (int)powers[k];
                adj_vals[3 * k + 1] = c * (int)powers[k];
                adj_vals[3 * k + 2] = (c == num_nodes - 1 ? 0 : c + 1) * (int)powers[k];
            }
            // Recursive / iterative enumeration of 3^n sums
            // Iterative using stack of depth n
            std::vector<int> s_idx(n, 0);
            int cur_sum = 0;
            for (int k = 0; k < n; ++k) cur_sum += adj_vals[3 * k + 0];
            while (true) {
                blocked[cur_sum] = 1;
                int k = n - 1;
                while (k >= 0) {
                    cur_sum -= adj_vals[3 * k + s_idx[k]];
                    if (++s_idx[k] < 3) {
                        cur_sum += adj_vals[3 * k + s_idx[k]];
                        break;
                    }
                    s_idx[k] = 0;
                    cur_sum += adj_vals[3 * k + 0];
                    --k;
                }
                if (k < 0) break;
            }
        };

        // Process each unique score level in descending order
        for (int64_t sc : uniq_scores) {
            // Find all remainders with score == sc
            std::vector<int> rems;
            for (int r = 0; r < mod; ++r) {
                if (score_by_rem[r] == sc) rems.push_back(r);
            }
            if (rems.size() == 1) {
                const auto &bkt = buckets[rems[0]];
                for (int32_t idx : bkt) {
                    if (!blocked[idx]) {
                        selected.push_back(idx);
                        block_neighbors(idx);
                    }
                }
            } else {
                // Merge-sort these buckets in ascending idx order
                std::vector<int32_t> merged;
                for (int r : rems) merged.insert(merged.end(), buckets[r].begin(), buckets[r].end());
                std::sort(merged.begin(), merged.end());
                for (int32_t idx : merged) {
                    if (!blocked[idx]) {
                        selected.push_back(idx);
                        block_neighbors(idx);
                    }
                }
            }
        }

        // Convert selected indices back to Python list of n-tuples
        PyObject *res = PyList_New((Py_ssize_t)selected.size());
        if (!res) return NULL;
        for (size_t i = 0; i < selected.size(); ++i) {
            PyObject *tup = PyTuple_New(n);
            int64_t tmp = selected[i];
            for (int k = n - 1; k >= 0; --k) {
                PyTuple_SET_ITEM(tup, k, PyLong_FromLong((long)(tmp % num_nodes)));
                tmp /= num_nodes;
            }
            PyList_SET_ITEM(res, (Py_ssize_t)i, tup);
        }
        return res;
    }

    // Fallback for num_nodes <= 2 (all vertices adjacent in C_1 or C_2)
    PyObject *res = PyList_New(1);
    PyObject *tup = PyTuple_New(n);
    for (int k = 0; k < n; ++k) PyTuple_SET_ITEM(tup, k, PyLong_FromLong(0));
    PyList_SET_ITEM(res, 0, tup);
    return res;
}

static PyMethodDef methods[] = {
    {"solve_cis", py_solve_cis, METH_VARARGS, "Fast cyclic independent set solver"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_cis_fast",
    NULL,
    -1,
    methods
};

PyMODINIT_FUNC PyInit__cis_fast(void) {
    return PyModule_Create(&moduledef);
}
