#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

struct Edge {
    double w;
    int u, v;
};

// Check 2-vertex-connectivity (connected and no articulation points)
static bool is_biconnected(int n, const std::vector<std::vector<int>>& adj) {
    for (int i = 0; i < n; ++i) {
        if ((int)adj[i].size() < 2) return false;
    }
    std::vector<int> disc(n, -1), low(n, 0), parent(n, -1);
    int timer = 0;
    int visited = 0;

    // Iterative Tarjan or recursive (n is small/moderate)
    bool has_ap = false;
    auto dfs = [&](auto&& self, int u) -> void {
        disc[u] = low[u] = timer++;
        visited++;
        int children = 0;
        for (int v : adj[u]) {
            if (disc[v] == -1) {
                children++;
                parent[v] = u;
                self(self, v);
                if (has_ap) return;
                low[u] = std::min(low[u], low[v]);
                if (parent[u] == -1 && children > 1) { has_ap = true; return; }
                if (parent[u] != -1 && low[v] >= disc[u]) { has_ap = true; return; }
            } else if (v != parent[u]) {
                low[u] = std::min(low[u], disc[v]);
            }
        }
    };
    dfs(dfs, 0);
    return !has_ap && visited == n;
}

// Fast pruning DFS with Warnsdorff / MRV + dead-end check for small/medium n
// Returns: 1 = found, 0 = proven infeasible, -1 = node budget exceeded
struct FastHamDFS {
    int n;
    const std::vector<uint64_t>* adj64;
    const std::vector<std::vector<int>>* adj;
    int budget;
    int nodes;
    std::vector<int> path;

    int run_u64(const std::vector<uint64_t>& a, std::vector<int>& out_tour, int max_nodes) {
        n = (int)a.size();
        adj64 = &a;
        budget = max_nodes;
        nodes = 0;
        path.assign(n + 1, 0);
        path[0] = 0;
        uint64_t full = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);
        uint64_t unvis = full & ~1ULL;
        int res = dfs64(0, 1, unvis);
        if (res == 1) {
            path[n] = 0;
            out_tour = path;
        }
        return res;
    }

    int dfs64(int u, int depth, uint64_t unvis) {
        if (++nodes > budget) return -1;
        if (depth == n) {
            return (((*adj64)[u] & 1ULL) != 0) ? 1 : 0;
        }
        uint64_t cands = (*adj64)[u] & unvis;
        if (!cands) return 0;

        // Prune: check remaining unvisited vertices for dead ends & forced moves
        // Every unvisited vertex w (except possibly one neighbor of u) must have at least
        // 1 neighbor in (unvis | 1ULL). Better: every unvisited vertex w not adjacent to u
        // needs degree >= 2 in (unvis | 1ULL); vertices adjacent to u need degree >= 1 in (unvis | 1ULL)
        // and at most ONE unvisited vertex can have degree 1 in (unvis | 1ULL) (it must be next!).
        int forced = -1;
        uint64_t rem = unvis;
        uint64_t unvis_plus_0 = unvis | 1ULL;
        int deg1_to_0 = 0;
        while (rem) {
            int w = __builtin_ctzll(rem);
            rem &= rem - 1;
            uint64_t nbrs = (*adj64)[w] & unvis_plus_0;
            int d = __builtin_popcountll(nbrs);
            if (d == 0) return 0;
            if (d == 1) {
                if (!(((*adj64)[u] >> w) & 1ULL)) {
                    // w is not adjacent to u, so w only has 1 available edge in total -> impossible
                    return 0;
                }
                if (forced != -1) {
                    // Two vertices both forced to be immediate next -> impossible
                    return 0;
                }
                forced = w;
            } else if (d == 2 && !(((*adj64)[u] >> w) & 1ULL)) {
                // Fine, both edges will be used
            }
            if ((nbrs & 1ULL) && d == 1) deg1_to_0++;
        }
        (void)deg1_to_0;
        // Also check 0 still has at least one neighbor in unvis
        if (((*adj64)[0] & unvis) == 0) return 0;

        if (forced != -1) {
            path[depth] = forced;
            return dfs64(forced, depth + 1, unvis ^ (1ULL << forced));
        }

        // Order candidates by ascending remaining degree (Warnsdorff heuristic)
        int order[64];
        int degs[64];
        int cnt = 0;
        uint64_t c = cands;
        while (c) {
            int v = __builtin_ctzll(c);
            c &= c - 1;
            order[cnt] = v;
            degs[cnt] = __builtin_popcountll((*adj64)[v] & unvis);
            cnt++;
        }
        // Small insertion sort
        for (int i = 1; i < cnt; ++i) {
            int kv = order[i], kd = degs[i];
            int j = i - 1;
            while (j >= 0 && degs[j] > kd) {
                order[j + 1] = order[j];
                degs[j + 1] = degs[j];
                --j;
            }
            order[j + 1] = kv;
            degs[j + 1] = kd;
        }

        // Symmetry breaking at depth 1: only try half the neighbors if undirected?
        // Actually for depth==1, reverse tour visits the other neighbor of 0, so we can skip
        // trying a neighbor v if all larger neighbors? No, careful: just try all, or if depth==1
        // we can skip the LAST candidate if only 2? Only if we enforce v_1 < v_{n-1}, which requires
        // passing v_1 down; simpler & fast enough without or with simple check.
        for (int i = 0; i < cnt; ++i) {
            int v = order[i];
            path[depth] = v;
            int r = dfs64(v, depth + 1, unvis ^ (1ULL << v));
            if (r != 0) return r;
        }
        return 0;
    }
};

// Exact bitmask DP for n <= 22: dp[mask] = bitmask of endpoints reachable from 0 visiting mask (bits 0..n-2 = verts 1..n-1)
static bool ham_cycle_dp(int n, const std::vector<uint64_t>& adj64, std::vector<int>& out_tour) {
    const int m = n - 1;
    const uint32_t full = (1U << m) - 1U;
    std::vector<uint32_t> dp(1U << m, 0U);
    uint32_t adj_s[24];
    for (int i = 0; i < m; ++i) {
        adj_s[i] = (uint32_t)(adj64[i + 1] >> 1);
    }
    uint32_t adj0 = (uint32_t)(adj64[0] >> 1);
    uint32_t tmp = adj0;
    while (tmp) {
        int b = __builtin_ctz(tmp);
        tmp &= tmp - 1;
        dp[1U << b] = (1U << b);
    }
    for (uint32_t mask = 1; mask < full; ++mask) {
        uint32_t cur = dp[mask];
        if (!cur) continue;
        uint32_t unvis = full ^ mask;
        while (cur) {
            int u = __builtin_ctz(cur);
            cur &= cur - 1;
            uint32_t nxt = adj_s[u] & unvis;
            while (nxt) {
                int v = __builtin_ctz(nxt);
                nxt &= nxt - 1;
                dp[mask | (1U << v)] |= (1U << v);
            }
        }
    }
    uint32_t end_cands = dp[full] & adj0;
    if (!end_cands) return false;

    // Reconstruct tour backwards
    out_tour.resize(n + 1);
    out_tour[0] = 0;
    out_tour[n] = 0;
    int cur_v = __builtin_ctz(end_cands);
    uint32_t mask = full;
    for (int pos = n - 1; pos >= 1; --pos) {
        out_tour[pos] = cur_v + 1;
        uint32_t prev_mask = mask ^ (1U << cur_v);
        if (prev_mask == 0) break;
        uint32_t prev_cands = dp[prev_mask] & adj_s[cur_v];
        cur_v = __builtin_ctz(prev_cands);
        mask = prev_mask;
    }
    return true;
}

// Returns: 1 = feasible (tour populated), 0 = infeasible, -1 = undecided (fallback)
static int decide_threshold(int n, const std::vector<double>& dist, double thr, std::vector<int>& out_tour) {
    std::vector<std::vector<int>> adj(n);
    std::vector<uint64_t> adj64;
    if (n <= 64) adj64.assign(n, 0ULL);

    for (int i = 0; i < n; ++i) {
        const double* row = &dist[(size_t)i * n];
        for (int j = i + 1; j < n; ++j) {
            if (row[j] <= thr) {
                adj[i].push_back(j);
                adj[j].push_back(i);
                if (n <= 64) {
                    adj64[i] |= (1ULL << j);
                    adj64[j] |= (1ULL << i);
                }
            }
        }
    }

    if (!is_biconnected(n, adj)) return 0;

    if (n <= 64) {
        FastHamDFS dfs;
        int budget = (n <= 22) ? 4096 : 250000;
        int r = dfs.run_u64(adj64, out_tour, budget);
        if (r != -1) return r;
        if (n <= 22) {
            return ham_cycle_dp(n, adj64, out_tour) ? 1 : 0;
        }
        return -1;
    }
    return -1;
}

static double tour_bottleneck(const std::vector<double>& dist, int n, const std::vector<int>& tour) {
    double bn = 0.0;
    for (int i = 0; i < n; ++i) {
        double w = dist[(size_t)tour[i] * n + tour[i + 1]];
        if (w > bn) bn = w;
    }
    return bn;
}

static std::vector<int> greedy_tour(int n, const std::vector<double>& dist) {
    std::vector<int> best_tour;
    double best_bn = std::numeric_limits<double>::infinity();
    int starts = std::min(n, 6);
    for (int s = 0; s < starts; ++s) {
        std::vector<uint8_t> vis(n, 0);
        std::vector<int> t;
        t.reserve(n + 1);
        int cur = s;
        vis[cur] = 1;
        t.push_back(cur);
        for (int step = 1; step < n; ++step) {
            int nxt = -1;
            double bd = std::numeric_limits<double>::infinity();
            const double* row = &dist[(size_t)cur * n];
            for (int j = 0; j < n; ++j) {
                if (!vis[j] && row[j] < bd) {
                    bd = row[j];
                    nxt = j;
                }
            }
            vis[nxt] = 1;
            t.push_back(nxt);
            cur = nxt;
        }
        // Rotate so 0 is at index 0
        int pos0 = 0;
        while (t[pos0] != 0) ++pos0;
        std::vector<int> rot(n + 1);
        for (int i = 0; i < n; ++i) rot[i] = t[(pos0 + i) % n];
        rot[n] = 0;
        // Quick 2-opt minimizing bottleneck
        bool improved = true;
        while (improved) {
            improved = false;
            double cur_bn = tour_bottleneck(dist, n, rot);
            for (int i = 0; i < n - 1 && !improved; ++i) {
                double e1 = dist[(size_t)rot[i] * n + rot[i + 1]];
                if (e1 < cur_bn) continue;
                for (int j = i + 2; j < n; ++j) {
                    if (i == 0 && j == n - 1) continue;
                    double n1 = dist[(size_t)rot[i] * n + rot[j]];
                    double n2 = dist[(size_t)rot[i + 1] * n + rot[j + 1]];
                    if (std::max(n1, n2) < cur_bn) {
                        std::reverse(rot.begin() + i + 1, rot.begin() + j + 1);
                        improved = true;
                        break;
                    }
                }
            }
        }
        double bn = tour_bottleneck(dist, n, rot);
        if (bn < best_bn) {
            best_bn = bn;
            best_tour = std::move(rot);
        }
    }
    return best_tour;
}

static PyObject* py_solve_btsp(PyObject* self, PyObject* arg) {
    PyObject* seq = PySequence_Fast(arg, "problem must be a sequence");
    if (!seq) return nullptr;
    Py_ssize_t n_ss = PySequence_Fast_GET_SIZE(seq);
    int n = (int)n_ss;
    if (n <= 1) {
        Py_DECREF(seq);
        PyObject* out = PyList_New(2);
        PyList_SET_ITEM(out, 0, PyLong_FromLong(0));
        PyList_SET_ITEM(out, 1, PyLong_FromLong(0));
        return out;
    }
    if (n == 2) {
        Py_DECREF(seq);
        PyObject* out = PyList_New(3);
        PyList_SET_ITEM(out, 0, PyLong_FromLong(0));
        PyList_SET_ITEM(out, 1, PyLong_FromLong(1));
        PyList_SET_ITEM(out, 2, PyLong_FromLong(0));
        return out;
    }

    std::vector<double> dist((size_t)n * n, 0.0);
    PyObject** rows = PySequence_Fast_ITEMS(seq);
    for (int i = 0; i < n; ++i) {
        PyObject* row = PySequence_Fast(rows[i], "row must be a sequence");
        if (!row) { Py_DECREF(seq); return nullptr; }
        PyObject** items = PySequence_Fast_ITEMS(row);
        double* drow = &dist[(size_t)i * n];
        for (int j = 0; j < n; ++j) {
            drow[j] = PyFloat_AsDouble(items[j]);
        }
        Py_DECREF(row);
    }
    Py_DECREF(seq);
    if (PyErr_Occurred()) return nullptr;

    // Symmetrize using upper triangle (matches reference nx.Graph(combinations(range(n), 2)))
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            dist[(size_t)j * n + i] = dist[(size_t)i * n + j];
        }
    }

    // Tight lower bound: every vertex needs at least 2 incident edges
    double lb = 0.0;
    for (int i = 0; i < n; ++i) {
        double m1 = std::numeric_limits<double>::infinity();
        double m2 = std::numeric_limits<double>::infinity();
        const double* row = &dist[(size_t)i * n];
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            double v = row[j];
            if (v < m1) { m2 = m1; m1 = v; }
            else if (v < m2) { m2 = v; }
        }
        if (m2 > lb) lb = m2;
    }

    // Greedy + 2-opt upper bound
    std::vector<int> best_tour = greedy_tour(n, dist);
    double ub = tour_bottleneck(dist, n, best_tour);

    // Collect candidate weights in [lb, ub]
    std::vector<double> cands;
    cands.reserve((size_t)n * (n - 1) / 2);
    for (int i = 0; i < n; ++i) {
        const double* row = &dist[(size_t)i * n];
        for (int j = i + 1; j < n; ++j) {
            double w = row[j];
            if (w >= lb && w <= ub) cands.push_back(w);
        }
    }
    std::sort(cands.begin(), cands.end());
    cands.erase(std::unique(cands.begin(), cands.end()), cands.end());

    if (!cands.empty()) {
        int lo = 0;
        int hi = (int)cands.size() - 1;
        std::vector<int> trial;
        while (lo < hi) {
            int mid = lo + (hi - lo) / 2;
            int r = decide_threshold(n, dist, cands[mid], trial);
            if (r == -1) {
                // Signal Python fallback
                Py_RETURN_NONE;
            }
            if (r == 1) {
                best_tour = trial;
                double actual_bn = tour_bottleneck(dist, n, best_tour);
                // Tighten hi to actual_bn
                auto it = std::lower_bound(cands.begin() + lo, cands.begin() + mid + 1, actual_bn);
                hi = (int)(it - cands.begin());
            } else {
                lo = mid + 1;
            }
        }
    }

    PyObject* out = PyList_New(n + 1);
    for (int i = 0; i <= n; ++i) {
        PyList_SET_ITEM(out, i, PyLong_FromLong(best_tour[i]));
    }
    return out;
}

static PyMethodDef BtspMethods[] = {
    {"solve_btsp", py_solve_btsp, METH_O, "Solve Bottleneck TSP"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef btspmodule = {
    PyModuleDef_HEAD_INIT, "_btsp", nullptr, -1, BtspMethods
};

} // namespace

PyMODINIT_FUNC PyInit__btsp(void) {
    return PyModule_Create(&btspmodule);
}
