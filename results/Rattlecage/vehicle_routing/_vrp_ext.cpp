#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <limits>

// Exact Asymmetric K-Vehicle Routing Problem (mTSP) Solver via
// Carpaneto-Toth Assignment-Problem Branch-and-Bound with O(N^2) incremental Hungarian!
//
// Key insight:
// Expand depot into K copies (indices m .. m+K-1, where customers are 0 .. m-1).
// Set cost(depot_a, depot_b) = INF so no empty routes exist.
// Any assignment with NO customer-only cycles (cycles not containing any depot copy)
// corresponds 1-to-1 with a valid K-route VRP solution of the exact same cost!

static constexpr int64_t INF_COST = 1000000000000LL;

struct APState {
    int N;
    std::vector<int64_t> u, v;
    std::vector<int> row_match, col_match;
    int64_t cost;
};

// Full Hungarian algorithm O(N^3) on cost matrix C (N x N)
static bool solve_ap_full(int N, const std::vector<int64_t> &C, APState &st) {
    st.N = N;
    st.u.assign(N, 0);
    st.v.assign(N, 0);
    st.row_match.assign(N, -1);
    st.col_match.assign(N, -1);

    // Initialize potentials u[i] = min_j C[i,j]
    for (int i = 0; i < N; ++i) {
        int64_t mn = INF_COST;
        const int64_t *ci = C.data() + (size_t)i * N;
        for (int j = 0; j < N; ++j) if (ci[j] < mn) mn = ci[j];
        st.u[i] = mn;
    }
    for (int j = 0; j < N; ++j) {
        int64_t mn = INF_COST;
        for (int i = 0; i < N; ++i) {
            int64_t val = C[(size_t)i * N + j] - st.u[i];
            if (val < mn) mn = val;
        }
        st.v[j] = mn;
    }

    std::vector<int64_t> dist(N);
    std::vector<int> pred(N);
    std::vector<uint8_t> vis(N);

    for (int start = 0; start < N; ++start) {
        std::fill(dist.begin(), dist.end(), INF_COST);
        std::fill(vis.begin(), vis.end(), 0);
        int cur_row = start;
        int sink = -1;
        int64_t delta = 0;

        // Shortest augmenting path (Dijkstra)
        for (int j = 0; j < N; ++j) {
            int64_t c = C[(size_t)cur_row * N + j];
            if (c < INF_COST / 2) {
                dist[j] = c - st.u[cur_row] - st.v[j];
                pred[j] = cur_row;
            }
        }

        while (true) {
            int j_best = -1;
            int64_t d_best = INF_COST;
            for (int j = 0; j < N; ++j) {
                if (!vis[j] && dist[j] < d_best) {
                    d_best = dist[j];
                    j_best = j;
                }
            }
            if (j_best == -1 || d_best >= INF_COST / 4) return false;
            delta = d_best;
            vis[j_best] = 1;
            if (st.col_match[j_best] == -1) {
                sink = j_best;
                break;
            }
            int i_next = st.col_match[j_best];
            const int64_t *ci = C.data() + (size_t)i_next * N;
            for (int j = 0; j < N; ++j) {
                if (vis[j]) continue;
                int64_t c = ci[j];
                if (c < INF_COST / 2) {
                    int64_t nd = delta + c - st.u[i_next] - st.v[j];
                    if (nd < dist[j]) {
                        dist[j] = nd;
                        pred[j] = i_next;
                    }
                }
            }
        }

        // Update dual potentials
        st.u[start] += delta;
        for (int j = 0; j < N; ++j) {
            if (vis[j]) {
                st.v[j] -= (delta - dist[j]);
                int i = st.col_match[j];
                if (i != -1) st.u[i] += (delta - dist[j]);
            }
        }

        // Augment matching along path
        int j = sink;
        while (true) {
            int i = pred[j];
            int prev_j = st.row_match[i];
            st.col_match[j] = i;
            st.row_match[i] = j;
            if (i == start) break;
            j = prev_j;
        }
    }

    int64_t total = 0;
    for (int i = 0; i < N; ++i) {
        int64_t c = C[(size_t)i * N + st.row_match[i]];
        if (c >= INF_COST / 2) return false;
        total += c;
    }
    st.cost = total;
    return true;
}

// Incremental O(N^2) Hungarian re-optimization after unmatching one row `unmatched_row`
// (called when forbidding arc (unmatched_row, old_col) while keeping duals u, v feasible!)
static bool reopt_ap_one(int N, const std::vector<int64_t> &C, APState &st, int unmatched_row) {
    int old_col = st.row_match[unmatched_row];
    st.row_match[unmatched_row] = -1;
    st.col_match[old_col] = -1;

    static thread_local std::vector<int64_t> dist;
    static thread_local std::vector<int> pred;
    static thread_local std::vector<uint8_t> vis;
    dist.assign(N, INF_COST);
    pred.assign(N, -1);
    vis.assign(N, 0);

    const int64_t *cs = C.data() + (size_t)unmatched_row * N;
    for (int j = 0; j < N; ++j) {
        int64_t c = cs[j];
        if (c < INF_COST / 2) {
            dist[j] = c - st.u[unmatched_row] - st.v[j];
            pred[j] = unmatched_row;
        }
    }

    int sink = -1;
    int64_t delta = 0;
    while (true) {
        int j_best = -1;
        int64_t d_best = INF_COST;
        for (int j = 0; j < N; ++j) {
            if (!vis[j] && dist[j] < d_best) {
                d_best = dist[j];
                j_best = j;
            }
        }
        if (j_best == -1 || d_best >= INF_COST / 4) return false;
        delta = d_best;
        vis[j_best] = 1;
        if (st.col_match[j_best] == -1) {
            sink = j_best;
            break;
        }
        int i_next = st.col_match[j_best];
        const int64_t *ci = C.data() + (size_t)i_next * N;
        for (int j = 0; j < N; ++j) {
            if (vis[j]) continue;
            int64_t c = ci[j];
            if (c < INF_COST / 2) {
                int64_t nd = delta + c - st.u[i_next] - st.v[j];
                if (nd < dist[j]) {
                    dist[j] = nd;
                    pred[j] = i_next;
                }
            }
        }
    }

    st.u[unmatched_row] += delta;
    for (int j = 0; j < N; ++j) {
        if (vis[j]) {
            st.v[j] -= (delta - dist[j]);
            int i = st.col_match[j];
            if (i != -1) st.u[i] += (delta - dist[j]);
        }
    }

    int j = sink;
    while (true) {
        int i = pred[j];
        int prev_j = st.row_match[i];
        st.col_match[j] = i;
        st.row_match[i] = j;
        if (i == unmatched_row) break;
        j = prev_j;
    }

    int64_t total = 0;
    for (int i = 0; i < N; ++i) {
        int64_t c = C[(size_t)i * N + st.row_match[i]];
        if (c >= INF_COST / 2) return false;
        total += c;
    }
    st.cost = total;
    return true;
}

// Find shortest customer-only cycle (no node >= m). Returns empty vector if solution is valid!
static std::vector<int> find_shortest_customer_subtour(int N, int m, const std::vector<int> &row_match) {
    std::vector<uint8_t> vis(N, 0);
    std::vector<int> best_cyc;

    for (int i = 0; i < N; ++i) {
        if (vis[i]) continue;
        std::vector<int> cyc;
        bool has_depot = false;
        int cur = i;
        while (!vis[cur]) {
            vis[cur] = 1;
            cyc.push_back(cur);
            if (cur >= m) has_depot = true;
            cur = row_match[cur];
        }
        if (!has_depot) {
            if (best_cyc.empty() || cyc.size() < best_cyc.size()) {
                best_cyc = std::move(cyc);
            }
        }
    }
    return best_cyc;
}

// Subtour patching heuristic to get a tight initial upper bound UB
static int64_t patch_subtours(int N, int m, const std::vector<int64_t> &C,
                              std::vector<int> match, std::vector<int> &best_match_out) {
    while (true) {
        std::vector<uint8_t> vis(N, 0);
        std::vector<int> bad_cyc;
        std::vector<int> good_nodes;
        for (int i = 0; i < N; ++i) {
            if (vis[i]) continue;
            std::vector<int> cyc;
            bool has_depot = false;
            int cur = i;
            while (!vis[cur]) {
                vis[cur] = 1;
                cyc.push_back(cur);
                if (cur >= m) has_depot = true;
                cur = match[cur];
            }
            if (has_depot) {
                for (int u : cyc) good_nodes.push_back(u);
            } else if (bad_cyc.empty()) {
                bad_cyc = std::move(cyc);
            }
        }
        if (bad_cyc.empty()) break;

        // Patch bad_cyc into good_nodes using minimum insertion delta
        int64_t best_delta = INF_COST;
        int ba = -1, bc = -1;
        for (int a : bad_cyc) {
            int b = match[a];
            int64_t cab = C[(size_t)a * N + b];
            for (int c : good_nodes) {
                int d = match[c];
                int64_t c_ad = C[(size_t)a * N + d];
                int64_t c_cb = C[(size_t)c * N + b];
                if (c_ad >= INF_COST / 2 || c_cb >= INF_COST / 2) continue;
                int64_t delta = (c_ad + c_cb) - (cab + C[(size_t)c * N + d]);
                if (delta < best_delta) {
                    best_delta = delta;
                    ba = a;
                    bc = c;
                }
            }
        }
        if (ba == -1) return INF_COST;
        int bb = match[ba];
        int bd = match[bc];
        match[ba] = bd;
        match[bc] = bb;
    }

    int64_t cost = 0;
    for (int i = 0; i < N; ++i) {
        int64_t c = C[(size_t)i * N + match[i]];
        if (c >= INF_COST / 2) return INF_COST;
        cost += c;
    }
    best_match_out = std::move(match);
    return cost;
}

struct VRPBnB {
    int N, m;
    std::vector<int64_t> C; // mutable cost matrix (modified & restored during DFS)
    std::vector<uint8_t> forced_row; // 1 if row i's outgoing arc is already forced
    int64_t best_cost = INF_COST;
    std::vector<int> best_match;
    int64_t nodes = 0;
    int64_t max_nodes = 1500000;
    bool aborted = false;

    void dfs(const APState &st) {
        if (aborted) return;
        if (st.cost >= best_cost) return;
        if (++nodes > max_nodes) { aborted = true; return; }

        std::vector<int> cyc = find_shortest_customer_subtour(N, m, st.row_match);
        if (cyc.empty()) {
            best_cost = st.cost;
            best_match = st.row_match;
            return;
        }

        // Collect unforced arcs in this shortest customer-only cycle
        std::vector<std::pair<int, int>> arcs;
        arcs.reserve(cyc.size());
        for (int u : cyc) {
            if (!forced_row[u]) {
                arcs.push_back({u, st.row_match[u]});
            }
        }
        if (arcs.empty()) return;

        // Carpaneto-Toth disjoint branching:
        // Branch t: force arcs[0..t-1], forbid arcs[t]
        // Save modified entries to restore cleanly after all branches
        struct SavedEntry { size_t idx; int64_t val; };
        std::vector<SavedEntry> saved_forced;
        std::vector<int> forced_rows_added;

        // Evaluate child AP states and sort by lower bound ascending before recursing!
        struct Child {
            int t;
            APState state;
        };
        std::vector<Child> children;
        children.reserve(arcs.size());

        // Actually, to avoid storing modified C per child, we can do DFS directly or
        // first compute quick lower-bound order if needed. Doing DFS directly in Carpaneto-Toth
        // order (or ordering arcs by max penalty = second-smallest reduced cost in row u) is super fast!
        // Sort arcs by highest regret (second-best reduced cost in row u) descending so forbidding first gives largest LB jump!
        std::vector<std::pair<int64_t, std::pair<int, int>>> ranked;
        ranked.reserve(arcs.size());
        for (auto &arc : arcs) {
            int u = arc.first, v_m = arc.second;
            int64_t min_rc = INF_COST;
            const int64_t *cu = C.data() + (size_t)u * N;
            for (int j = 0; j < N; ++j) {
                if (j == v_m) continue;
                int64_t c = cu[j];
                if (c < INF_COST / 2) {
                    int64_t rc = c - st.u[u] - st.v[j];
                    if (rc < min_rc) min_rc = rc;
                }
            }
            ranked.push_back({min_rc, arc});
        }
        std::sort(ranked.begin(), ranked.end(), [](const auto &a, const auto &b) {
            return a.first > b.first;
        });

        for (size_t t = 0; t < ranked.size(); ++t) {
            if (aborted || st.cost >= best_cost) break;
            int u = ranked[t].second.first;
            int v_m = ranked[t].second.second;

            // Forbid (u, v_m)
            size_t forbid_idx = (size_t)u * N + v_m;
            int64_t old_forbid_val = C[forbid_idx];
            C[forbid_idx] = INF_COST;

            APState child_st = st;
            if (reopt_ap_one(N, C, child_st, u)) {
                if (child_st.cost < best_cost) {
                    dfs(child_st);
                }
            }

            // Restore (u, v_m)
            C[forbid_idx] = old_forbid_val;

            // Now FORCE (u, v_m) for all subsequent branches t' > t!
            if (t + 1 < ranked.size()) {
                forced_row[u] = 1;
                forced_rows_added.push_back(u);
                // Set C[u, j] = INF for j != v_m, and C[i, v_m] = INF for i != u
                for (int j = 0; j < N; ++j) {
                    if (j == v_m) continue;
                    size_t idx = (size_t)u * N + j;
                    if (C[idx] < INF_COST) {
                        saved_forced.push_back({idx, C[idx]});
                        C[idx] = INF_COST;
                    }
                }
                for (int i = 0; i < N; ++i) {
                    if (i == u) continue;
                    size_t idx = (size_t)i * N + v_m;
                    if (C[idx] < INF_COST) {
                        saved_forced.push_back({idx, C[idx]});
                        C[idx] = INF_COST;
                    }
                }
            }
        }

        // Restore all forced modifications in reverse
        for (auto it = saved_forced.rbegin(); it != saved_forced.rend(); ++it) {
            C[it->idx] = it->val;
        }
        for (int u : forced_rows_added) forced_row[u] = 0;
    }
};

static PyObject *solve_vrp_fast(PyObject *self, PyObject *args) {
    PyObject *D_obj;
    int K, depot;
    if (!PyArg_ParseTuple(args, "Oii", &D_obj, &K, &depot)) return NULL;

    int n = (int)PyList_GET_SIZE(D_obj);
    int m = n - 1; // number of customers
    if (K <= 0 || K > m) Py_RETURN_NONE;

    // Map customer indices 0..m-1 to original node IDs
    std::vector<int> cust_id;
    cust_id.reserve(m);
    for (int i = 0; i < n; ++i) if (i != depot) cust_id.push_back(i);

    std::vector<int64_t> D_orig((size_t)n * n);
    for (int i = 0; i < n; ++i) {
        PyObject *row = PyList_GET_ITEM(D_obj, i);
        for (int j = 0; j < n; ++j) {
            D_orig[(size_t)i * n + j] = PyLong_AsLongLong(PyList_GET_ITEM(row, j));
        }
    }
    if (PyErr_Occurred()) return NULL;

    int N = m + K;
    std::vector<int64_t> C((size_t)N * N, INF_COST);

    for (int i = 0; i < m; ++i) {
        int oi = cust_id[i];
        for (int j = 0; j < m; ++j) {
            if (i == j) continue;
            int64_t d = D_orig[(size_t)oi * n + cust_id[j]];
            if (d > 0) C[(size_t)i * N + j] = d;
        }
        int64_t d_to_dep = D_orig[(size_t)oi * n + depot];
        if (d_to_dep > 0) {
            for (int r = 0; r < K; ++r) C[(size_t)i * N + (m + r)] = d_to_dep;
        }
    }
    for (int r = 0; r < K; ++r) {
        for (int j = 0; j < m; ++j) {
            int64_t d_from_dep = D_orig[(size_t)depot * n + cust_id[j]];
            if (d_from_dep > 0) C[(size_t)(m + r) * N + j] = d_from_dep;
        }
    }

    APState root;
    if (!solve_ap_full(N, C, root)) Py_RETURN_NONE;

    VRPBnB bnb;
    bnb.N = N;
    bnb.m = m;
    bnb.C = std::move(C);
    bnb.forced_row.assign(N, 0);

    // Check if root AP is ALREADY valid (no customer-only subtours!)
    if (find_shortest_customer_subtour(N, m, root.row_match).empty()) {
        bnb.best_cost = root.cost;
        bnb.best_match = root.row_match;
    } else {
        // Compute tight initial UB via subtour patching
        bnb.best_cost = patch_subtours(N, m, bnb.C, root.row_match, bnb.best_match);
        bnb.dfs(root);
    }

    if (bnb.aborted || bnb.best_match.empty()) Py_RETURN_NONE;

    // Reconstruct the K routes starting from depot copies m .. m+K-1
    PyObject *routes = PyList_New(K);
    for (int r = 0; r < K; ++r) {
        PyObject *route = PyList_New(0);
        PyObject *dep_obj = PyLong_FromLong(depot);
        PyList_Append(route, dep_obj);
        Py_DECREF(dep_obj);

        int cur = bnb.best_match[m + r];
        while (cur < m) {
            PyObject *node_obj = PyLong_FromLong(cust_id[cur]);
            PyList_Append(route, node_obj);
            Py_DECREF(node_obj);
            cur = bnb.best_match[cur];
        }
        PyObject *dep_end = PyLong_FromLong(depot);
        PyList_Append(route, dep_end);
        Py_DECREF(dep_end);

        PyList_SET_ITEM(routes, r, route);
    }
    return routes;
}

static PyMethodDef VrpMethods[] = {
    {"solve_vrp_fast", solve_vrp_fast, METH_VARARGS, "Fast Carpaneto-Toth AP Branch-and-Bound VRP solver."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef vrpmodule = {
    PyModuleDef_HEAD_INIT,
    "_vrp_ext",
    NULL,
    -1,
    VrpMethods
};

PyMODINIT_FUNC PyInit__vrp_ext(void) {
    return PyModule_Create(&vrpmodule);
}
