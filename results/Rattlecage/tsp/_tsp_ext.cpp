#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <algorithm>
#include <limits>

/*
 * Exact Asymmetric Traveling Salesman Problem (ATSP) Solver:
 * - For n <= 13: Exact Held-Karp DP.
 * - For n > 13: Carpaneto-Toth Branch-and-Bound with Assignment Problem (AP) relaxation,
 *   Karp-Steele subtour patching + Or-opt initial upper bound,
 *   and O(n^2) incremental Dijkstra augmenting-path AP updates with early UB pruning.
 */

static constexpr int INF = 1000000000;

/* Exact Held-Karp DP for small n <= 14 */
static std::vector<int> solve_held_karp(int n, const std::vector<int> &C) {
    if (n <= 1) return {0, 0};
    if (n == 2) return {0, 1, 0};
    int m = n - 1;
    int full = (1 << m) - 1;
    std::vector<int> dp((size_t)(full + 1) * m, INF);
    std::vector<int8_t> parent((size_t)(full + 1) * m, -1);

    for (int i = 0; i < m; i++) {
        dp[(1 << i) * m + i] = C[0 * n + (i + 1)];
    }

    for (int mask = 1; mask <= full; mask++) {
        int rem = full ^ mask;
        if (rem == 0) continue;
        int cur_bits = mask;
        while (cur_bits) {
            int last = __builtin_ctz(cur_bits);
            cur_bits &= cur_bits - 1;
            int base = dp[mask * m + last];
            if (base >= INF) continue;
            const int *row = &C[(last + 1) * n];
            int nxt_bits = rem;
            while (nxt_bits) {
                int nxt = __builtin_ctz(nxt_bits);
                nxt_bits &= nxt_bits - 1;
                int nmask = mask | (1 << nxt);
                int cost = base + row[nxt + 1];
                int idx = nmask * m + nxt;
                if (cost < dp[idx]) {
                    dp[idx] = cost;
                    parent[idx] = (int8_t)last;
                }
            }
        }
    }

    int best_cost = INF, best_last = 0;
    for (int i = 0; i < m; i++) {
        int cost = dp[full * m + i] + C[(i + 1) * n + 0];
        if (cost < best_cost) {
            best_cost = cost;
            best_last = i;
        }
    }

    std::vector<int> tour(n + 1, 0);
    int mask = full;
    int cur = best_last;
    for (int pos = n - 1; pos >= 1; pos--) {
        tour[pos] = cur + 1;
        int prev = parent[mask * m + cur];
        mask ^= (1 << cur);
        cur = prev;
    }
    return tour;
}

struct ATSPSolver {
    int n;
    std::vector<int> base_C; /* Original n x n cost matrix (diagonal = INF) */
    int UB;
    std::vector<int> best_tour; /* length n, best_tour[i] = next city from i */

    /* Full O(n^3) Hungarian / Jonker-Volgenant from scratch on cost matrix C */
    int solve_ap_full(const int *C, int *u, int *v, int *rm, int *cm) const {
        for (int i = 0; i < n; i++) {
            int mn = INF;
            const int *row = C + i * n;
            for (int j = 0; j < n; j++) if (row[j] < mn) mn = row[j];
            u[i] = mn;
            rm[i] = -1;
            cm[i] = -1;
        }
        for (int j = 0; j < n; j++) {
            int mn = INF;
            for (int i = 0; i < n; i++) {
                int val = C[i * n + j] - u[i];
                if (val < mn) mn = val;
            }
            v[j] = mn;
        }
        /* Greedy initial matching on 0-reduced-cost edges */
        for (int i = 0; i < n; i++) {
            const int *row = C + i * n;
            int ui = u[i];
            for (int j = 0; j < n; j++) {
                if (cm[j] == -1 && row[j] - ui - v[j] == 0) {
                    rm[i] = j;
                    cm[j] = i;
                    break;
                }
            }
        }
        /* Augment remaining unmatched rows */
        std::vector<int> dist(n), pred(n);
        std::vector<uint8_t> vis_col(n);
        for (int start_row = 0; start_row < n; start_row++) {
            if (rm[start_row] != -1) continue;
            if (!augment_one(C, start_row, INF, 0, u, v, rm, cm, dist.data(), pred.data(), vis_col.data())) {
                return INF;
            }
        }
        int lb = 0;
        for (int i = 0; i < n; i++) lb += u[i] + v[i];
        return lb;
    }

    /*
     * Single Dijkstra shortest augmenting path from unmatched row `start_row`.
     * Updates duals (u, v) and primal matching (rm, cm) in place.
     * Early-aborts and returns false if `base_lb + d >= ub_limit` (cannot improve UB!).
     */
    bool augment_one(
        const int *C, int start_row, int ub_limit, int base_lb,
        int *u, int *v, int *rm, int *cm,
        int *dist, int *pred, uint8_t *vis_col
    ) const {
        const int *srow = C + start_row * n;
        int us = u[start_row];
        for (int j = 0; j < n; j++) {
            int cj = srow[j];
            dist[j] = (cj >= INF) ? INF : (cj - us - v[j]);
            pred[j] = start_row;
            vis_col[j] = 0;
        }

        int end_col = -1;
        int d_min = 0;

        while (true) {
            int best_j = -1;
            int best_d = INF;
            for (int j = 0; j < n; j++) {
                if (!vis_col[j] && dist[j] < best_d) {
                    best_d = dist[j];
                    best_j = j;
                }
            }
            if (best_j == -1 || best_d >= INF) return false;
            if (base_lb + best_d >= ub_limit) return false; /* Early UB pruning! */

            d_min = best_d;
            vis_col[best_j] = 1;

            int matched_row = cm[best_j];
            if (matched_row == -1) {
                end_col = best_j;
                break;
            }

            /* Relax edges from matched_row */
            const int *mrow = C + matched_row * n;
            int um = u[matched_row];
            for (int j = 0; j < n; j++) {
                if (vis_col[j]) continue;
                int cj = mrow[j];
                if (cj >= INF) continue;
                int nd = d_min + (cj - um - v[j]);
                if (nd < dist[j]) {
                    dist[j] = nd;
                    pred[j] = matched_row;
                }
            }
        }

        /* Update duals so reduced costs stay >= 0 and tight along augmenting path */
        u[start_row] += d_min;
        for (int j = 0; j < n; j++) {
            if (vis_col[j]) {
                int delta = d_min - dist[j];
                if (j != end_col) {
                    u[cm[j]] += delta;
                }
                v[j] -= delta;
            }
        }

        /* Flip matching along augmenting path */
        int cur_col = end_col;
        while (true) {
            int r = pred[cur_col];
            int prev_col = rm[r];
            rm[r] = cur_col;
            cm[cur_col] = r;
            if (r == start_row) break;
            cur_col = prev_col;
        }
        return true;
    }

    /* Extract tour cost and improve with Or-opt (relocate 1, 2, 3 consecutive cities) */
    void improve_tour(std::vector<int> &order) {
        int cost = 0;
        for (int i = 0; i < n; i++) {
            cost += base_C[order[i] * n + order[(i + 1) % n]];
        }
        /* Fast Or-opt local search for ATSP */
        bool improved = true;
        while (improved) {
            improved = false;
            for (int seg_len = 1; seg_len <= 3; seg_len++) {
                if (seg_len >= n - 1) break;
                for (int i = 0; i < n; i++) {
                    int prev_i = order[(i + n - 1) % n];
                    int first = order[i];
                    int last = order[(i + seg_len - 1) % n];
                    int next_last = order[(i + seg_len) % n];
                    int rem_gain = base_C[prev_i * n + first] + base_C[last * n + next_last] - base_C[prev_i * n + next_last];

                    for (int k = seg_len + 1; k < n; k++) {
                        int pos = (i + k - 1) % n;
                        int a = order[pos];
                        int b = order[(pos + 1) % n];
                        int ins_cost = base_C[a * n + first] + base_C[last * n + b] - base_C[a * n + b];
                        if (ins_cost < rem_gain) {
                            /* Perform relocation */
                            std::vector<int> new_order;
                            new_order.reserve(n);
                            std::vector<int> seg(seg_len);
                            std::vector<uint8_t> in_seg(n, 0);
                            for (int s = 0; s < seg_len; s++) {
                                int idx = (i + s) % n;
                                seg[s] = order[idx];
                                in_seg[idx] = 1;
                            }
                            for (int idx = 0; idx < n; idx++) {
                                if (!in_seg[idx]) {
                                    new_order.push_back(order[idx]);
                                    if (idx == pos) {
                                        for (int s = 0; s < seg_len; s++) new_order.push_back(seg[s]);
                                    }
                                }
                            }
                            order.swap(new_order);
                            cost += ins_cost - rem_gain;
                            improved = true;
                            break;
                        }
                    }
                    if (improved) break;
                }
                if (improved) break;
            }
        }

        if (cost < UB) {
            UB = cost;
            for (int i = 0; i < n; i++) best_tour[order[i]] = order[(i + 1) % n];
        }
    }

    /* Karp-Steele subtour patching from AP matching rm[] */
    void patch_and_update_ub(const int *rm) {
        std::vector<int> nxt(rm, rm + n);
        std::vector<int> comp(n, -1);
        while (true) {
            std::fill(comp.begin(), comp.end(), -1);
            int ncomp = 0;
            std::vector<std::vector<int>> cycles;
            for (int i = 0; i < n; i++) {
                if (comp[i] != -1) continue;
                std::vector<int> cyc;
                int cur = i;
                while (comp[cur] == -1) {
                    comp[cur] = ncomp;
                    cyc.push_back(cur);
                    cur = nxt[cur];
                }
                cycles.push_back(std::move(cyc));
                ncomp++;
            }
            if (ncomp == 1) {
                improve_tour(cycles[0]);
                return;
            }
            /* Merge largest cycle with another cycle at minimum patching cost */
            int best_delta = INF;
            int best_a = -1, best_c = -1;
            /* Pick largest cycle c0 */
            int c0 = 0;
            for (int k = 1; k < ncomp; k++) if (cycles[k].size() > cycles[c0].size()) c0 = k;
            for (int a : cycles[c0]) {
                int b = nxt[a];
                int cab = base_C[a * n + b];
                for (int k = 0; k < ncomp; k++) {
                    if (k == c0) continue;
                    for (int c : cycles[k]) {
                        int d = nxt[c];
                        int delta = base_C[a * n + d] + base_C[c * n + b] - cab - base_C[c * n + d];
                        if (delta < best_delta) {
                            best_delta = delta;
                            best_a = a;
                            best_c = c;
                        }
                    }
                }
            }
            int b = nxt[best_a];
            int d = nxt[best_c];
            nxt[best_a] = d;
            nxt[best_c] = b;
        }
    }

    struct NodeState {
        std::vector<int> C;
        std::vector<int> u, v, rm, cm;
        std::vector<uint8_t> fixed_out; /* 1 if outgoing edge from i is forced */
        std::vector<int> path_head, path_tail, path_len;
        int lb;
    };

    /* Check shortest subtour; returns cycle vertices (size == n means Hamiltonian!) */
    void find_shortest_cycle(const int *rm, const uint8_t *fixed_out, std::vector<int> &best_cyc) const {
        std::vector<uint8_t> vis(n, 0);
        best_cyc.clear();
        int best_unfixed = INF;
        int best_len = INF;
        for (int i = 0; i < n; i++) {
            if (vis[i]) continue;
            std::vector<int> cyc;
            int cur = i;
            int unfixed = 0;
            while (!vis[cur]) {
                vis[cur] = 1;
                cyc.push_back(cur);
                if (!fixed_out[cur]) unfixed++;
                cur = rm[cur];
            }
            if ((int)cyc.size() == n) {
                best_cyc = std::move(cyc);
                return;
            }
            /* Carpaneto-Toth rule: pick subtour with fewest unfixed edges (tie-break: shortest) */
            if (unfixed < best_unfixed || (unfixed == best_unfixed && (int)cyc.size() < best_len)) {
                best_unfixed = unfixed;
                best_len = (int)cyc.size();
                best_cyc = std::move(cyc);
            }
        }
    }

    void branch_and_bound(NodeState &node) {
        if (node.lb >= UB) return;

        std::vector<int> cyc;
        find_shortest_cycle(node.rm.data(), node.fixed_out.data(), cyc);
        if ((int)cyc.size() == n) {
            if (node.lb < UB) {
                UB = node.lb;
                best_tour = node.rm;
            }
            return;
        }

        /* Collect unfixed edges of this subtour */
        std::vector<std::pair<int, int>> edges;
        edges.reserve(cyc.size());
        for (int a : cyc) {
            if (!node.fixed_out[a]) {
                edges.push_back({a, node.rm[a]});
            }
        }
        if (edges.empty()) return;

        /* Create disjoint children:
         * Child k forbids edges[k] and forces edges[0..k-1].
         * We compute child lower bounds incrementally and sort children by LB ascending! */
        std::vector<int> dist(n), pred(n);
        std::vector<uint8_t> vis_col(n);

        /* Maintain running forced state as k increases */
        std::vector<int> run_C = node.C;
        std::vector<int> run_u = node.u;
        std::vector<int> run_v = node.v;
        std::vector<int> run_rm = node.rm;
        std::vector<int> run_cm = node.cm;
        std::vector<uint8_t> run_fixed = node.fixed_out;
        std::vector<int> run_head = node.path_head;
        std::vector<int> run_tail = node.path_tail;
        std::vector<int> run_len = node.path_len;
        int run_lb = node.lb;

        std::vector<NodeState> children;
        children.reserve(edges.size());

        for (size_t k = 0; k < edges.size(); k++) {
            int a = edges[k].first;
            int b = edges[k].second;

            /* Build child k by forbidding (a, b) from running state */
            if (run_lb < UB) {
                NodeState child;
                child.C = run_C;
                child.u = run_u;
                child.v = run_v;
                child.rm = run_rm;
                child.cm = run_cm;
                child.fixed_out = run_fixed;
                child.path_head = run_head;
                child.path_tail = run_tail;
                child.path_len = run_len;

                child.C[a * n + b] = INF;
                bool ok = true;
                int clb = run_lb;
                if (child.rm[a] == b) {
                    child.rm[a] = -1;
                    child.cm[b] = -1;
                    ok = augment_one(
                        child.C.data(), a, UB, clb,
                        child.u.data(), child.v.data(),
                        child.rm.data(), child.cm.data(),
                        dist.data(), pred.data(), vis_col.data()
                    );
                    if (ok) {
                        clb = 0;
                        for (int i = 0; i < n; i++) clb += child.u[i] + child.v[i];
                    }
                }
                if (ok && clb < UB) {
                    child.lb = clb;
                    /* Check immediately if child is already a complete tour! */
                    int cnt = 0, cur = 0;
                    do { cur = child.rm[cur]; cnt++; } while (cur != 0 && cnt <= n);
                    if (cnt == n) {
                        UB = clb;
                        best_tour = child.rm;
                    } else {
                        children.push_back(std::move(child));
                    }
                }
            }

            /* Now FORCE edge (a, b) in running state for subsequent children k+1.. */
            if (k + 1 < edges.size()) {
                int h_a = run_head[a];
                int t_b = run_tail[b];
                int new_len = run_len[a] + run_len[b];
                if (h_a == b && new_len < n) break; /* Would close a premature subtour! */

                run_fixed[a] = 1;
                /* Update path endpoints */
                run_tail[h_a] = t_b;
                run_head[t_b] = h_a;
                run_len[h_a] = new_len;
                run_len[t_b] = new_len;
                run_head[a] = h_a; run_tail[a] = t_b; run_len[a] = new_len;
                run_head[b] = h_a; run_tail[b] = t_b; run_len[b] = new_len;

                /* Set all other entries in row a and col b to INF */
                for (int j = 0; j < n; j++) if (j != b) run_C[a * n + j] = INF;
                for (int i = 0; i < n; i++) if (i != a) run_C[i * n + b] = INF;
                /* Also forbid premature closure (t_b -> h_a) if path length < n */
                bool closed_edge_affected = false;
                if (new_len < n) {
                    run_C[t_b * n + h_a] = INF;
                    if (run_rm[t_b] == h_a) closed_edge_affected = true;
                }

                /* Note: since (a, b) was ALREADY in run_rm (from subtour), row a & col b stay matched!
                 * Only if (t_b -> h_a) was in run_rm do we need 1 augmenting path! */
                if (closed_edge_affected) {
                    run_rm[t_b] = -1;
                    run_cm[h_a] = -1;
                    bool ok = augment_one(
                        run_C.data(), t_b, UB, run_lb,
                        run_u.data(), run_v.data(),
                        run_rm.data(), run_cm.data(),
                        dist.data(), pred.data(), vis_col.data()
                    );
                    if (!ok) break;
                    run_lb = 0;
                    for (int i = 0; i < n; i++) run_lb += run_u[i] + run_v[i];
                    if (run_lb >= UB) break;
                }
            }
        }

        if (children.empty()) return;

        /* Sort children by ascending LB for best-first DFS */
        std::sort(children.begin(), children.end(), [](const NodeState &x, const NodeState &y) {
            return x.lb < y.lb;
        });

        for (auto &ch : children) {
            if (ch.lb >= UB) break;
            branch_and_bound(ch);
        }
    }

    std::vector<int> solve(int N, std::vector<int> C) {
        n = N;
        if (n <= 13) return solve_held_karp(n, C);
        base_C = std::move(C);
        for (int i = 0; i < n; i++) base_C[i * n + i] = INF;

        NodeState root;
        root.C = base_C;
        root.u.resize(n);
        root.v.resize(n);
        root.rm.resize(n);
        root.cm.resize(n);
        root.fixed_out.assign(n, 0);
        root.path_head.resize(n);
        root.path_tail.resize(n);
        root.path_len.assign(n, 1);
        for (int i = 0; i < n; i++) { root.path_head[i] = i; root.path_tail[i] = i; }

        root.lb = solve_ap_full(root.C.data(), root.u.data(), root.v.data(), root.rm.data(), root.cm.data());
        UB = INF;
        best_tour.assign(n, 0);

        /* Check if root AP is already a single tour */
        int cnt = 0, cur = 0;
        do { cur = root.rm[cur]; cnt++; } while (cur != 0 && cnt <= n);
        if (cnt == n) {
            UB = root.lb;
            best_tour = root.rm;
        } else {
            patch_and_update_ub(root.rm.data());
            if (root.lb < UB) {
                branch_and_bound(root);
            }
        }

        std::vector<int> path;
        path.reserve(n + 1);
        cur = 0;
        for (int i = 0; i < n; i++) {
            path.push_back(cur);
            cur = best_tour[cur];
        }
        path.push_back(0);
        return path;
    }
};

static PyObject *solve_tsp(PyObject *self, PyObject *problem) {
    Py_ssize_t n = PyList_CheckExact(problem) ? PyList_GET_SIZE(problem) : PySequence_Size(problem);
    if (n <= 1) {
        PyObject *out = PyList_New(2);
        PyList_SET_ITEM(out, 0, PyLong_FromLong(0));
        PyList_SET_ITEM(out, 1, PyLong_FromLong(0));
        return out;
    }

    std::vector<int> C((size_t)n * (size_t)n);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *row = PyList_GET_ITEM(problem, i);
        int *crow = &C[(size_t)i * (size_t)n];
        for (Py_ssize_t j = 0; j < n; j++) {
            crow[j] = (int)PyLong_AsLong(PyList_GET_ITEM(row, j));
        }
    }

    ATSPSolver solver;
    std::vector<int> tour = solver.solve((int)n, std::move(C));

    PyObject *out = PyList_New((Py_ssize_t)tour.size());
    for (size_t i = 0; i < tour.size(); i++) {
        PyList_SET_ITEM(out, (Py_ssize_t)i, PyLong_FromLong(tour[i]));
    }
    return out;
}

static PyMethodDef methods[] = {
    {"solve", solve_tsp, METH_O, "Exact ATSP solver via Carpaneto-Toth B&B + Held-Karp"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "_tsp_ext", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__tsp_ext(void) {
    return PyModule_Create(&moduledef);
}
