#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

static constexpr double INF = 1e300;

// Word-array bitset for arbitrary n, with specialized fast path for n <= 64
struct SetCover64 {
    int n;
    std::vector<uint64_t> balls; // candidate balls
    std::vector<int> cand_id;
    std::vector<int> solution;

    bool solve_rec(uint64_t uncov, int rem_k, const std::vector<int>& active) {
        if (uncov == 0ULL) return true;
        if (rem_k == 0) return false;

        // Iterative dominance & unit-propagation reduction
        std::vector<int> cands;
        cands.reserve(active.size());
        std::vector<uint64_t> covs;
        covs.reserve(active.size());
        for (int idx : active) {
            uint64_t m = balls[idx] & uncov;
            if (m) {
                if (m == uncov) {
                    solution.push_back(cand_id[idx]);
                    return true;
                }
                cands.push_back(idx);
                covs.push_back(m);
            }
        }
        if (rem_k == 1) return false;

        size_t forced_start = solution.size();
        bool changed = true;
        while (changed) {
            changed = false;
            if (uncov == 0ULL) return true;
            if (rem_k == 0) { solution.resize(forced_start); return false; }

            // Re-mask and remove empty / dominated candidates
            int m = (int)cands.size();
            for (int i = 0; i < m; ++i) {
                covs[i] &= uncov;
                if (covs[i] == uncov && uncov != 0ULL) {
                    solution.push_back(cand_id[cands[i]]);
                    return true;
                }
            }
            // Sort by descending popcount for quick dominance elimination
            // Small insertion/compact
            int w = 0;
            for (int i = 0; i < m; ++i) {
                if (covs[i] == 0ULL) continue;
                bool dominated = false;
                for (int j = 0; j < m; ++j) {
                    if (i == j || covs[j] == 0ULL) continue;
                    if ((covs[i] & covs[j]) == covs[i]) {
                        if (covs[i] != covs[j] || j < i) {
                            dominated = true;
                            break;
                        }
                    }
                }
                if (!dominated) {
                    cands[w] = cands[i];
                    covs[w] = covs[i];
                    ++w;
                }
            }
            cands.resize(w);
            covs.resize(w);
            if (w == 0) { solution.resize(forced_start); return false; }
            if (rem_k == 1) { solution.resize(forced_start); return false; }

            // Check vertex coverage counts -> unit propagation
            uint64_t rem = uncov;
            while (rem) {
                int v = __builtin_ctzll(rem);
                rem &= rem - 1;
                uint64_t vbit = 1ULL << v;
                int cnt = 0, last = -1;
                for (int i = 0; i < w; ++i) {
                    if (covs[i] & vbit) {
                        last = i;
                        if (++cnt > 1) break;
                    }
                }
                if (cnt == 0) { solution.resize(forced_start); return false; }
                if (cnt == 1) {
                    solution.push_back(cand_id[cands[last]]);
                    uncov &= ~covs[last];
                    --rem_k;
                    changed = true;
                    break;
                }
            }
        }

        if (uncov == 0ULL) return true;
        if (rem_k == 0) { solution.resize(forced_start); return false; }

        int w = (int)cands.size();
        // Max cover bound
        int max_pop = 0;
        for (int i = 0; i < w; ++i) {
            int p = __builtin_popcountll(covs[i]);
            if (p > max_pop) max_pop = p;
        }
        int uncov_cnt = __builtin_popcountll(uncov);
        if (uncov_cnt > rem_k * max_pop) {
            solution.resize(forced_start);
            return false;
        }

        // MRV vertex + independent-set lower bound
        int best_v = -1, best_deg = 1e9;
        uint64_t rem = uncov;
        int v_list[64];
        int v_deg[64];
        int nv = 0;
        while (rem) {
            int v = __builtin_ctzll(rem);
            rem &= rem - 1;
            uint64_t vbit = 1ULL << v;
            int d = 0;
            for (int i = 0; i < w; ++i) if (covs[i] & vbit) ++d;
            v_list[nv] = v;
            v_deg[nv] = d;
            ++nv;
            if (d < best_deg) {
                best_deg = d;
                best_v = v;
            }
        }

        // Disjoint packing lower bound (greedy over vertices ordered by ascending degree)
        if (rem_k >= 2 && nv > rem_k) {
            int idx_ord[64];
            for (int i = 0; i < nv; ++i) idx_ord[i] = i;
            std::sort(idx_ord, idx_ord + nv, [&](int a, int b) { return v_deg[a] < v_deg[b]; });
            uint64_t blocked = 0ULL;
            int indep = 0;
            for (int t = 0; t < nv; ++t) {
                int v = v_list[idx_ord[t]];
                uint64_t vbit = 1ULL << v;
                if (blocked & vbit) continue;
                ++indep;
                if (indep > rem_k) {
                    solution.resize(forced_start);
                    return false;
                }
                for (int i = 0; i < w; ++i) {
                    if (covs[i] & vbit) blocked |= covs[i];
                }
            }
        }

        // Collect candidates covering best_v, sorted by descending coverage
        uint64_t vbit = 1ULL << best_v;
        std::vector<int> branch;
        branch.reserve(best_deg);
        for (int i = 0; i < w; ++i) {
            if (covs[i] & vbit) branch.push_back(i);
        }
        std::sort(branch.begin(), branch.end(), [&](int a, int b) {
            return __builtin_popcountll(covs[a]) > __builtin_popcountll(covs[b]);
        });

        for (int bi : branch) {
            solution.push_back(cand_id[cands[bi]]);
            if (solve_rec(uncov & ~covs[bi], rem_k - 1, cands)) return true;
            solution.pop_back();
        }
        solution.resize(forced_start);
        return false;
    }

    bool solve(int n_, int k, const std::vector<double>& dist, double R, std::vector<int>& out) {
        n = n_;
        balls.assign(n, 0ULL);
        cand_id.resize(n);
        std::vector<int> active(n);
        for (int u = 0; u < n; ++u) {
            uint64_t mask = 0ULL;
            const double* row = &dist[(size_t)u * n];
            for (int v = 0; v < n; ++v) {
                if (row[v] <= R) mask |= (1ULL << v);
            }
            balls[u] = mask;
            cand_id[u] = u;
            active[u] = u;
        }
        solution.clear();
        uint64_t uncov = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);
        if (solve_rec(uncov, k, active)) {
            out = solution;
            return true;
        }
        return false;
    }
};

// General bitset set cover for n > 64
struct SetCoverBig {
    int n, W;
    std::vector<std::vector<uint64_t>> balls;
    std::vector<int> solution;

    static int popcnt(const std::vector<uint64_t>& a) {
        int s = 0;
        for (uint64_t x : a) s += __builtin_popcountll(x);
        return s;
    }
    static bool is_zero(const std::vector<uint64_t>& a) {
        for (uint64_t x : a) if (x) return false;
        return true;
    }
    static bool is_subset(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
        for (size_t i = 0; i < a.size(); ++i) if (a[i] & ~b[i]) return false;
        return true;
    }

    bool solve_rec(std::vector<uint64_t> uncov, int rem_k, const std::vector<int>& active) {
        if (is_zero(uncov)) return true;
        if (rem_k == 0) return false;
        size_t forced_start = solution.size();

        std::vector<int> cands;
        std::vector<std::vector<uint64_t>> covs;
        for (int idx : active) {
            std::vector<uint64_t> m(W);
            bool any = false, all = true;
            for (int j = 0; j < W; ++j) {
                m[j] = balls[idx][j] & uncov[j];
                if (m[j]) any = true;
                if (m[j] != uncov[j]) all = false;
            }
            if (any) {
                if (all) { solution.push_back(idx); return true; }
                cands.push_back(idx);
                covs.push_back(std::move(m));
            }
        }
        if (rem_k == 1 || cands.empty()) { solution.resize(forced_start); return false; }

        int w = (int)cands.size();
        // Dominance + MRV
        std::vector<uint8_t> dead(w, 0);
        for (int i = 0; i < w; ++i) {
            if (dead[i]) continue;
            for (int j = 0; j < w; ++j) {
                if (i == j || dead[j]) continue;
                if (is_subset(covs[i], covs[j])) {
                    if (covs[i] != covs[j] || j < i) { dead[i] = 1; break; }
                }
            }
        }
        int nw = 0;
        for (int i = 0; i < w; ++i) {
            if (!dead[i]) {
                cands[nw] = cands[i];
                covs[nw] = std::move(covs[i]);
                ++nw;
            }
        }
        cands.resize(nw);
        covs.resize(nw);
        w = nw;

        int max_pop = 0;
        for (int i = 0; i < w; ++i) max_pop = std::max(max_pop, popcnt(covs[i]));
        if (popcnt(uncov) > rem_k * max_pop) { solution.resize(forced_start); return false; }

        int best_v = -1, best_deg = 1e9;
        for (int j = 0; j < W; ++j) {
            uint64_t word = uncov[j];
            while (word) {
                int b = __builtin_ctzll(word);
                word &= word - 1;
                int v = j * 64 + b;
                uint64_t vbit = 1ULL << b;
                int d = 0;
                for (int i = 0; i < w; ++i) if (covs[i][j] & vbit) ++d;
                if (d == 0) { solution.resize(forced_start); return false; }
                if (d < best_deg) { best_deg = d; best_v = v; }
                if (d == 1) break;
            }
            if (best_deg == 1) break;
        }

        int wj = best_v >> 6;
        uint64_t vbit = 1ULL << (best_v & 63);
        std::vector<int> branch;
        for (int i = 0; i < w; ++i) if (covs[i][wj] & vbit) branch.push_back(i);
        std::sort(branch.begin(), branch.end(), [&](int a, int b) {
            return popcnt(covs[a]) > popcnt(covs[b]);
        });

        for (int bi : branch) {
            solution.push_back(cands[bi]);
            std::vector<uint64_t> next_u(W);
            for (int j = 0; j < W; ++j) next_u[j] = uncov[j] & ~covs[bi][j];
            if (solve_rec(std::move(next_u), rem_k - 1, cands)) return true;
            solution.pop_back();
        }
        solution.resize(forced_start);
        return false;
    }

    bool solve(int n_, int k, const std::vector<double>& dist, double R, std::vector<int>& out) {
        n = n_;
        W = (n + 63) / 64;
        balls.assign(n, std::vector<uint64_t>(W, 0ULL));
        std::vector<int> active(n);
        for (int u = 0; u < n; ++u) {
            const double* row = &dist[(size_t)u * n];
            for (int v = 0; v < n; ++v) {
                if (row[v] <= R) balls[u][v >> 6] |= (1ULL << (v & 63));
            }
            active[u] = u;
        }
        std::vector<uint64_t> uncov(W, ~0ULL);
        if (n % 64 != 0) uncov[W - 1] = (1ULL << (n % 64)) - 1ULL;
        solution.clear();
        if (solve_rec(std::move(uncov), k, active)) {
            out = solution;
            return true;
        }
        return false;
    }
};

static PyObject* py_solve_kcenters(PyObject* self, PyObject* args) {
    PyObject* g_dict = nullptr;
    int k = 0;
    if (!PyArg_ParseTuple(args, "O!i", &PyDict_Type, &g_dict, &k)) return nullptr;

    Py_ssize_t dict_size = PyDict_Size(g_dict);
    if (dict_size == 0 || k == 0) {
        return PyList_New(0);
    }

    // Collect nodes that have at least one edge (matches nx.Graph built from edges),
    // or all keys if graph has isolated nodes.
    // Wait: in kcenters.py, graph.add_edge(v, w, weight=d) adds nodes v, w.
    // First pass: map all keys in G_dict (and any neighbors) to integer IDs.
    std::unordered_map<std::string, int> name_to_id;
    name_to_id.reserve((size_t)dict_size * 2);
    std::vector<PyObject*> id_to_obj;
    id_to_obj.reserve((size_t)dict_size);

    auto get_id = [&](PyObject* key) -> int {
        Py_ssize_t len = 0;
        const char* s = PyUnicode_AsUTF8AndSize(key, &len);
        std::string sv(s, (size_t)len);
        auto it = name_to_id.find(sv);
        if (it != name_to_id.end()) return it->second;
        int id = (int)id_to_obj.size();
        name_to_id.emplace(std::move(sv), id);
        id_to_obj.push_back(key);
        return id;
    };

    // First register all nodes that appear in edges (matching nx.Graph)
    std::vector<std::tuple<int, int, double>> edges;
    edges.reserve((size_t)dict_size * 8);
    PyObject *key, *val;
    Py_ssize_t pos = 0;
    while (PyDict_Next(g_dict, &pos, &key, &val)) {
        if (!PyDict_Check(val)) continue;
        if (PyDict_Size(val) == 0) continue;
        int u = get_id(key);
        PyObject *nb_key, *nb_val;
        Py_ssize_t nb_pos = 0;
        while (PyDict_Next(val, &nb_pos, &nb_key, &nb_val)) {
            int v = get_id(nb_key);
            double w = PyFloat_AsDouble(nb_val);
            edges.emplace_back(u, v, w);
        }
    }
    if (PyErr_Occurred()) return nullptr;

    int n = (int)id_to_obj.size();
    if (n == 0) {
        return PyList_New(0);
    }
    if (k >= n) {
        PyObject* out = PyList_New(n);
        for (int i = 0; i < n; ++i) {
            Py_INCREF(id_to_obj[i]);
            PyList_SET_ITEM(out, i, id_to_obj[i]);
        }
        return out;
    }

    // Build APSP matrix
    std::vector<double> dist((size_t)n * n, INF);
    for (int i = 0; i < n; ++i) dist[(size_t)i * n + i] = 0.0;

    if (n <= 180) {
        for (auto& [u, v, w] : edges) {
            // Overwrite like nx.Graph.add_edge
            dist[(size_t)u * n + v] = w;
            dist[(size_t)v * n + u] = w;
        }
        for (int m = 0; m < n; ++m) {
            const double* dm = &dist[(size_t)m * n];
            for (int i = 0; i < n; ++i) {
                double dim = dist[(size_t)i * n + m];
                if (dim >= INF * 0.5) continue;
                double* di = &dist[(size_t)i * n];
                for (int j = 0; j < n; ++j) {
                    double nd = dim + dm[j];
                    if (nd < di[j]) di[j] = nd;
                }
            }
        }
    } else {
        // Deduplicate into adjacency list (overwrite semantics like nx.Graph)
        std::vector<std::vector<std::pair<int, double>>> adj(n);
        std::vector<double> adj_mat;
        for (auto& [u, v, w] : edges) {
            adj[u].push_back({v, w});
            adj[v].push_back({u, w});
        }
        using P = std::pair<double, int>;
        std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
        for (int s = 0; s < n; ++s) {
            double* ds = &dist[(size_t)s * n];
            pq.push({0.0, s});
            while (!pq.empty()) {
                auto [d, u] = pq.top();
                pq.pop();
                if (d > ds[u]) continue;
                for (auto [v, w] : adj[u]) {
                    double nd = d + w;
                    if (nd < ds[v]) {
                        ds[v] = nd;
                        pq.push({nd, v});
                    }
                }
            }
        }
    }

    // Check 1-center first
    int c0 = 0;
    double best_ecc = INF;
    for (int i = 0; i < n; ++i) {
        double ecc = 0.0;
        const double* row = &dist[(size_t)i * n];
        for (int j = 0; j < n; ++j) if (row[j] > ecc) ecc = row[j];
        if (ecc < best_ecc) { best_ecc = ecc; c0 = i; }
    }
    if (k == 1) {
        PyObject* out = PyList_New(1);
        Py_INCREF(id_to_obj[c0]);
        PyList_SET_ITEM(out, 0, id_to_obj[c0]);
        return out;
    }

    // Gonzalez farthest-first heuristic for upper bound + k+1 independent set lower bound
    std::vector<int> best_centers;
    best_centers.reserve(k);
    best_centers.push_back(c0);
    std::vector<double> min_d(n);
    for (int i = 0; i < n; ++i) min_d[i] = dist[(size_t)c0 * n + i];

    double min_pair_kp1 = INF;
    while ((int)best_centers.size() < k) {
        int far = 0;
        double fd = -1.0;
        for (int i = 0; i < n; ++i) {
            if (min_d[i] > fd) { fd = min_d[i]; far = i; }
        }
        if (fd < min_pair_kp1) min_pair_kp1 = fd;
        best_centers.push_back(far);
        const double* row = &dist[(size_t)far * n];
        for (int i = 0; i < n; ++i) {
            if (row[i] < min_d[i]) min_d[i] = row[i];
        }
    }
    double ub = 0.0;
    for (int i = 0; i < n; ++i) if (min_d[i] > ub) ub = min_d[i];
    if (ub < min_pair_kp1) min_pair_kp1 = ub;
    double lb = 0.5 * min_pair_kp1;

    // Collect unique distances in [lb - 1e-12, ub)
    std::vector<double> cands;
    cands.reserve((size_t)n * (n - 1) / 2);
    for (int i = 0; i < n; ++i) {
        const double* row = &dist[(size_t)i * n];
        for (int j = i + 1; j < n; ++j) {
            double d = row[j];
            if (d >= lb - 1e-12 && d < ub - 1e-15) cands.push_back(d);
        }
    }
    std::sort(cands.begin(), cands.end());
    cands.erase(std::unique(cands.begin(), cands.end()), cands.end());

    if (!cands.empty()) {
        int lo = 0, hi = (int)cands.size() - 1;
        std::vector<int> trial;
        SetCover64 sc64;
        SetCoverBig scbig;
        while (lo <= hi) {
            int mid = lo + (hi - lo) / 2;
            bool ok = (n <= 64)
                ? sc64.solve(n, k, dist, cands[mid], trial)
                : scbig.solve(n, k, dist, cands[mid], trial);
            if (ok) {
                best_centers = trial;
                // Compute actual max distance of trial to tighten hi
                double actual = 0.0;
                for (int v = 0; v < n; ++v) {
                    double md = INF;
                    for (int c : best_centers) {
                        double d = dist[(size_t)c * n + v];
                        if (d < md) md = d;
                    }
                    if (md > actual) actual = md;
                }
                auto it = std::lower_bound(cands.begin() + lo, cands.begin() + mid, actual - 1e-15);
                hi = (int)(it - cands.begin()) - 1;
            } else {
                lo = mid + 1;
            }
        }
    }

    PyObject* out = PyList_New((Py_ssize_t)best_centers.size());
    for (size_t i = 0; i < best_centers.size(); ++i) {
        PyObject* lbl = id_to_obj[best_centers[i]];
        Py_INCREF(lbl);
        PyList_SET_ITEM(out, (Py_ssize_t)i, lbl);
    }
    return out;
}

static PyMethodDef KCentersMethods[] = {
    {"solve_kcenters", py_solve_kcenters, METH_VARARGS, "Solve exact k-centers"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef kcentersmodule = {
    PyModuleDef_HEAD_INIT, "_kcenters", nullptr, -1, KCentersMethods
};

} // namespace

PyMODINIT_FUNC PyInit__kcenters(void) {
    return PyModule_Create(&kcentersmodule);
}
