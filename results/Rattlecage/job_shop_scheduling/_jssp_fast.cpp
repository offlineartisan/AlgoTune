#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

static constexpr int MAX_N = 256;
static constexpr int MAX_M = 32;

struct JSSP {
    int M, J, N;
    int op_job[MAX_N], op_mach[MAX_N], op_dur[MAX_N];
    int job_start[MAX_M], job_len[MAX_M];
    int mach_ops[MAX_M][MAX_M];
    int mach_cnt[MAX_M];

    int best_ub;
    int best_starts[MAX_N];
    int root_lb;
    int64_t nodes;
    int64_t node_limit;
    bool timed_out;

    struct State {
        int r[MAX_N];
        int q[MAX_N];
        uint32_t m_succ[MAX_N];
        uint32_t m_pred[MAX_N];
    };

    inline int jps_lb(int m, const int *r, const int *q) const {
        const int *ops = mach_ops[m];
        const int k = mach_cnt[m];
        if (k == 0) return 0;
        if (k == 1) {
            int u = ops[0];
            return r[u] + op_dur[u] + q[u];
        }
        int idx[MAX_M], rem[MAX_M], r_arr[MAX_M], q_arr[MAX_M];
        for (int i = 0; i < k; ++i) {
            idx[i] = i;
            int u = ops[i];
            r_arr[i] = r[u];
            rem[i] = op_dur[u];
            q_arr[i] = q[u];
        }
        for (int i = 1; i < k; ++i) {
            int key = idx[i], rv = r_arr[key], j = i - 1;
            while (j >= 0 && r_arr[idx[j]] > rv) { idx[j + 1] = idx[j]; --j; }
            idx[j + 1] = key;
        }
        int t = 0, next_i = 0, done = 0, lb = 0;
        int avail[MAX_M], navail = 0;
        while (done < k) {
            if (navail == 0) t = r_arr[idx[next_i]];
            while (next_i < k && r_arr[idx[next_i]] <= t) avail[navail++] = idx[next_i++];
            int best_a = 0;
            for (int a = 1; a < navail; ++a) {
                if (q_arr[avail[a]] > q_arr[avail[best_a]]) best_a = a;
            }
            int cur = avail[best_a];
            int next_rel = (next_i < k) ? r_arr[idx[next_i]] : 1000000000;
            int run = std::min(rem[cur], next_rel - t);
            t += run;
            rem[cur] -= run;
            if (rem[cur] == 0) {
                int cand = t + q_arr[cur];
                if (cand > lb) lb = cand;
                avail[best_a] = avail[--navail];
                done++;
            }
        }
        return lb;
    }

    int giffler_thompson(int rule, uint64_t &rng, int *starts_out) const {
        int next_op[MAX_M], rem_work[MAX_M], rem_ops[MAX_M], job_ready[MAX_M], mach_ready[MAX_M];
        for (int m = 0; m < M; ++m) mach_ready[m] = 0;
        for (int j = 0; j < J; ++j) {
            next_op[j] = job_start[j];
            rem_ops[j] = job_len[j];
            job_ready[j] = 0;
            int w = 0;
            for (int k = 0; k < job_len[j]; ++k) w += op_dur[job_start[j] + k];
            rem_work[j] = w;
        }
        int scheduled = 0, mk = 0;
        while (scheduled < N) {
            int min_ef = 1000000000, crit_m = -1;
            for (int j = 0; j < J; ++j) {
                if (rem_ops[j] == 0) continue;
                int u = next_op[j], m = op_mach[u];
                int ef = std::max(job_ready[j], mach_ready[m]) + op_dur[u];
                if (ef < min_ef) { min_ef = ef; crit_m = m; }
            }
            int best_j = -1, best_score = -1000000000;
            for (int j = 0; j < J; ++j) {
                if (rem_ops[j] == 0) continue;
                int u = next_op[j];
                if (op_mach[u] != crit_m) continue;
                int es = std::max(job_ready[j], mach_ready[crit_m]);
                if (es < min_ef) {
                    int sc = 0;
                    if (rule == 0) sc = rem_work[j] * 100 - es;
                    else if (rule == 1) sc = rem_ops[j] * 1000 + rem_work[j];
                    else if (rule == 2) sc = op_dur[u] * 100 + rem_work[j];
                    else if (rule == 3) sc = -op_dur[u] * 100 + rem_work[j];
                    else if (rule == 4) sc = (rem_work[j] - op_dur[u]) * 100 - es;
                    else {
                        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                        sc = rem_work[j] * 4 + (int)(rng % 37) - es * 2;
                    }
                    if (sc > best_score) { best_score = sc; best_j = j; }
                }
            }
            int u = next_op[best_j];
            int es = std::max(job_ready[best_j], mach_ready[crit_m]);
            int ef = es + op_dur[u];
            starts_out[u] = es;
            if (ef > mk) mk = ef;
            job_ready[best_j] = ef;
            mach_ready[crit_m] = ef;
            rem_work[best_j] -= op_dur[u];
            rem_ops[best_j]--;
            next_op[best_j]++;
            scheduled++;
        }
        return mk;
    }

    bool propagate(State &st, int ub, uint32_t dirty_m) const {
        uint32_t dirty_j = (1u << J) - 1u;
        while (dirty_m || dirty_j) {
            // Propagate r and q along dirty jobs and machine arcs
            bool rq_changed = true;
            while (rq_changed) {
                rq_changed = false;
                uint32_t dj = dirty_j;
                dirty_j = 0;
                while (dj) {
                    int j = __builtin_ctz(dj);
                    dj &= dj - 1;
                    int s = job_start[j], len = job_len[j];
                    for (int k = 1; k < len; ++k) {
                        int u = s + k - 1, v = s + k;
                        int nr = st.r[u] + op_dur[u];
                        if (nr > st.r[v]) {
                            st.r[v] = nr;
                            if (nr + op_dur[v] + st.q[v] >= ub) return false;
                            dirty_m |= (1u << op_mach[v]);
                            rq_changed = true;
                        }
                    }
                    for (int k = len - 2; k >= 0; --k) {
                        int u = s + k, v = s + k + 1;
                        int nq = op_dur[v] + st.q[v];
                        if (nq > st.q[u]) {
                            st.q[u] = nq;
                            if (st.r[u] + op_dur[u] + nq >= ub) return false;
                            dirty_m |= (1u << op_mach[u]);
                            rq_changed = true;
                        }
                    }
                }
                uint32_t dm_arc = dirty_m;
                while (dm_arc) {
                    int m = __builtin_ctz(dm_arc);
                    dm_arc &= dm_arc - 1;
                    const int *ops = mach_ops[m];
                    int k = mach_cnt[m];
                    for (int i = 0; i < k; ++i) {
                        int u = ops[i];
                        uint32_t sm = st.m_succ[u];
                        if (!sm) continue;
                        int u_end = st.r[u] + op_dur[u];
                        while (sm) {
                            int b = __builtin_ctz(sm);
                            sm &= sm - 1;
                            int v = ops[b];
                            if (u_end > st.r[v]) {
                                st.r[v] = u_end;
                                if (u_end + op_dur[v] + st.q[v] >= ub) return false;
                                dirty_j |= (1u << op_job[v]);
                                dirty_m |= (1u << m);
                                rq_changed = true;
                            }
                            int nq = op_dur[v] + st.q[v];
                            if (nq > st.q[u]) {
                                st.q[u] = nq;
                                if (st.r[u] + op_dur[u] + nq >= ub) return false;
                                dirty_j |= (1u << op_job[u]);
                                dirty_m |= (1u << m);
                                rq_changed = true;
                            }
                        }
                    }
                }
            }

            // Machine-level propagation ONLY on dirty machines!
            uint32_t dm = dirty_m;
            dirty_m = 0;
            while (dm) {
                int m = __builtin_ctz(dm);
                dm &= dm - 1;
                const int *ops = mach_ops[m];
                int k = mach_cnt[m];
                if (k <= 1) continue;

                // 1) JPS lower bound
                if (jps_lb(m, st.r, st.q) >= ub) return false;

                // 2) Pairwise immediate selections
                for (int i = 0; i < k; ++i) {
                    int u = ops[i];
                    uint32_t dec = st.m_succ[u] | st.m_pred[u];
                    for (int j = i + 1; j < k; ++j) {
                        if (dec & (1u << j)) continue;
                        int v = ops[j];
                        bool uv_ok = (st.r[u] + op_dur[u] + op_dur[v] + st.q[v] < ub);
                        bool vu_ok = (st.r[v] + op_dur[v] + op_dur[u] + st.q[u] < ub);
                        if (!uv_ok && !vu_ok) return false;
                        if (!uv_ok) {
                            st.m_succ[v] |= (1u << i);
                            st.m_pred[u] |= (1u << j);
                            dirty_m |= (1u << m);
                        } else if (!vu_ok) {
                            st.m_succ[u] |= (1u << j);
                            st.m_pred[v] |= (1u << i);
                            dirty_m |= (1u << m);
                        }
                    }
                }

                // 3) Carlier-Pinson PRIMAL edge-finding (tighten r[u], force S -> u)
                int ord_q[MAX_M], ord_r[MAX_M];
                for (int i = 0; i < k; ++i) { ord_q[i] = i; ord_r[i] = i; }
                for (int i = 1; i < k; ++i) {
                    int key = ord_q[i], qv = st.q[ops[key]], j = i - 1;
                    while (j >= 0 && st.q[ops[ord_q[j]]] < qv) { ord_q[j + 1] = ord_q[j]; --j; }
                    ord_q[j + 1] = key;
                }
                for (int i = 1; i < k; ++i) {
                    int key = ord_r[i], rv = st.r[ops[key]], j = i - 1;
                    while (j >= 0 && st.r[ops[ord_r[j]]] > rv) { ord_r[j + 1] = ord_r[j]; --j; }
                    ord_r[j + 1] = key;
                }

                for (int ci = 0; ci < k; ++ci) {
                    int u = ops[ci];
                    int min_r = 1000000000, min_q_s = 1000000000, sum_p = 0, max_end = 0;
                    for (int t = 0; t < k; ++t) {
                        int j = ord_q[t];
                        if (j == ci) continue;
                        int v = ops[j];
                        if (st.r[v] < min_r) min_r = st.r[v];
                        if (st.q[v] < min_q_s) min_q_s = st.q[v];
                        sum_p += op_dur[v];
                        int end_s = min_r + sum_p;
                        if (end_s > max_end) max_end = end_s;
                        if (std::min(st.r[u], min_r) + op_dur[u] + sum_p + min_q_s >= ub) {
                            for (int t2 = 0; t2 <= t; ++t2) {
                                int j2 = ord_q[t2];
                                if (j2 == ci) continue;
                                if (!(st.m_pred[u] & (1u << j2))) {
                                    if (st.m_succ[u] & (1u << j2)) return false;
                                    st.m_pred[u] |= (1u << j2);
                                    st.m_succ[ops[j2]] |= (1u << ci);
                                    dirty_m |= (1u << m);
                                }
                            }
                            if (max_end > st.r[u]) {
                                st.r[u] = max_end;
                                if (max_end + op_dur[u] + st.q[u] >= ub) return false;
                                dirty_j |= (1u << op_job[u]);
                                dirty_m |= (1u << m);
                            }
                        }
                    }

                    // 4) Carlier-Pinson DUAL edge-finding (tighten q[u], force u -> S)
                    int min_q = 1000000000, min_r_s = 1000000000;
                    sum_p = 0;
                    int max_tail = 0;
                    for (int t = k - 1; t >= 0; --t) {
                        int j = ord_r[t]; // descending r!
                        if (j == ci) continue;
                        int v = ops[j];
                        if (st.q[v] < min_q) min_q = st.q[v];
                        if (st.r[v] < min_r_s) min_r_s = st.r[v];
                        sum_p += op_dur[v];
                        int tail_s = min_q + sum_p;
                        if (tail_s > max_tail) max_tail = tail_s;
                        if (min_r_s + op_dur[u] + sum_p + std::min(st.q[u], min_q) >= ub) {
                            for (int t2 = k - 1; t2 >= t; --t2) {
                                int j2 = ord_r[t2];
                                if (j2 == ci) continue;
                                if (!(st.m_succ[u] & (1u << j2))) {
                                    if (st.m_pred[u] & (1u << j2)) return false;
                                    st.m_succ[u] |= (1u << j2);
                                    st.m_pred[ops[j2]] |= (1u << ci);
                                    dirty_m |= (1u << m);
                                }
                            }
                            if (max_tail > st.q[u]) {
                                st.q[u] = max_tail;
                                if (st.r[u] + op_dur[u] + max_tail >= ub) return false;
                                dirty_j |= (1u << op_job[u]);
                                dirty_m |= (1u << m);
                            }
                        }
                    }
                }
            }
        }
        return true;
    }

    bool find_branch_pair(const State &st, int &out_m, int &out_i, int &out_j) const {
        bool any_conflict = false;
        int best_m = -1, best_i = -1, best_j = -1, best_crit = -1;
        for (int m = 0; m < M; ++m) {
            const int *ops = mach_ops[m];
            int k = mach_cnt[m];
            for (int i = 0; i < k; ++i) {
                int u = ops[i];
                uint32_t dec = st.m_succ[u] | st.m_pred[u];
                for (int j = i + 1; j < k; ++j) {
                    int v = ops[j];
                    bool ov = (st.r[u] < st.r[v] + op_dur[v] && st.r[v] < st.r[u] + op_dur[u]);
                    if (ov) any_conflict = true;
                    if (dec & (1u << j)) continue;
                    int c_uv = st.r[u] + op_dur[u] + op_dur[v] + st.q[v];
                    int c_vu = st.r[v] + op_dur[v] + op_dur[u] + st.q[u];
                    int sc = std::min(c_uv, c_vu) * 1000 + std::max(c_uv, c_vu) + (ov ? 1000000 : 0);
                    if (sc > best_crit) {
                        best_crit = sc; best_m = m; best_i = i; best_j = j;
                    }
                }
            }
        }
        if (!any_conflict) return false;
        out_m = best_m; out_i = best_i; out_j = best_j;
        return (best_m >= 0);
    }

    void dfs(State &st, uint32_t dirty_m) {
        if (timed_out) return;
        if (++nodes > node_limit) { timed_out = true; return; }
        if (!propagate(st, best_ub, dirty_m)) return;

        int bm = -1, bi = -1, bj = -1;
        if (!find_branch_pair(st, bm, bi, bj)) {
            int mk = 0;
            for (int u = 0; u < N; ++u) {
                int e = st.r[u] + op_dur[u];
                if (e > mk) mk = e;
            }
            if (mk < best_ub) {
                best_ub = mk;
                std::memcpy(best_starts, st.r, (size_t)N * sizeof(int));
            }
            return;
        }

        int u = mach_ops[bm][bi];
        int v = mach_ops[bm][bj];
        int c_uv = st.r[u] + op_dur[u] + op_dur[v] + st.q[v];
        int c_vu = st.r[v] + op_dur[v] + op_dur[u] + st.q[u];
        uint32_t dm = (1u << bm);

        if (c_uv <= c_vu) {
            {
                State child = st;
                child.m_succ[u] |= (1u << bj);
                child.m_pred[v] |= (1u << bi);
                dfs(child, dm);
            }
            if (!timed_out && c_vu < best_ub && root_lb < best_ub) {
                st.m_succ[v] |= (1u << bi);
                st.m_pred[u] |= (1u << bj);
                dfs(st, dm);
            }
        } else {
            {
                State child = st;
                child.m_succ[v] |= (1u << bi);
                child.m_pred[u] |= (1u << bj);
                dfs(child, dm);
            }
            if (!timed_out && c_uv < best_ub && root_lb < best_ub) {
                st.m_succ[u] |= (1u << bj);
                st.m_pred[v] |= (1u << bi);
                dfs(st, dm);
            }
        }
    }
};

static PyObject *py_solve_jssp(PyObject *self, PyObject *args) {
    int M;
    PyObject *jobs_obj;
    int64_t node_limit = 80000;
    if (!PyArg_ParseTuple(args, "iO|L", &M, &jobs_obj, &node_limit)) return NULL;

    int J = (int)PySequence_Size(jobs_obj);
    int total_N = 0;
    for (int j = 0; j < J; ++j) {
        PyObject *job = PySequence_GetItem(jobs_obj, j);
        total_N += (int)PySequence_Size(job);
        Py_DECREF(job);
    }
    if (M > MAX_M || J > MAX_M || total_N > MAX_N) {
        // Fallback to CP-SAT for very large instances
        PyObject *ret = PyTuple_New(4);
        PyTuple_SET_ITEM(ret, 0, PyBool_FromLong(0));
        PyTuple_SET_ITEM(ret, 1, PyLong_FromLong(1000000000));
        PyTuple_SET_ITEM(ret, 2, PyLong_FromLong(0));
        PyTuple_SET_ITEM(ret, 3, PyList_New(0));
        return ret;
    }

    JSSP prob;
    prob.M = M;
    prob.J = J;
    prob.N = 0;
    std::memset(prob.mach_cnt, 0, sizeof(prob.mach_cnt));

    for (int j = 0; j < J; ++j) {
        PyObject *job = PySequence_GetItem(jobs_obj, j);
        int len = (int)PySequence_Size(job);
        prob.job_start[j] = prob.N;
        prob.job_len[j] = len;
        for (int k = 0; k < len; ++k) {
            PyObject *op = PySequence_GetItem(job, k);
            PyObject *m_obj = PySequence_GetItem(op, 0);
            PyObject *d_obj = PySequence_GetItem(op, 1);
            int m = (int)PyLong_AsLong(m_obj);
            int d = (int)PyLong_AsLong(d_obj);
            Py_DECREF(m_obj); Py_DECREF(d_obj); Py_DECREF(op);
            int u = prob.N++;
            prob.op_job[u] = j;
            prob.op_mach[u] = m;
            prob.op_dur[u] = d;
            prob.mach_ops[m][prob.mach_cnt[m]++] = u;
        }
        Py_DECREF(job);
    }

    JSSP::State root;
    std::memset(&root, 0, sizeof(root));
    int lb = 0;
    for (int j = 0; j < J; ++j) {
        int s = prob.job_start[j], len = prob.job_len[j];
        int acc = 0;
        for (int k = 0; k < len; ++k) { root.r[s + k] = acc; acc += prob.op_dur[s + k]; }
        if (acc > lb) lb = acc;
        acc = 0;
        for (int k = len - 1; k >= 0; --k) { root.q[s + k] = acc; acc += prob.op_dur[s + k]; }
    }
    for (int m = 0; m < M; ++m) {
        int mlb = prob.jps_lb(m, root.r, root.q);
        if (mlb > lb) lb = mlb;
    }
    prob.root_lb = lb;

    prob.best_ub = 1000000000;
    int cand_starts[MAX_N];
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    for (int rule = 0; rule < 40; ++rule) {
        int mk = prob.giffler_thompson(rule, rng, cand_starts);
        if (mk < prob.best_ub) {
            prob.best_ub = mk;
            std::memcpy(prob.best_starts, cand_starts, (size_t)prob.N * sizeof(int));
            if (prob.best_ub == prob.root_lb) break;
        }
    }

    bool proven = (prob.best_ub == prob.root_lb);
    if (!proven) {
        prob.nodes = 0;
        prob.node_limit = node_limit;
        prob.timed_out = false;
        uint32_t all_m = (M == 32) ? ~0u : ((1u << M) - 1u);
        prob.dfs(root, all_m);
        if (!prob.timed_out) proven = true;
    }

    PyObject *sched = PyList_New(J);
    for (int j = 0; j < J; ++j) {
        int s = prob.job_start[j], len = prob.job_len[j];
        PyObject *jl = PyList_New(len);
        for (int k = 0; k < len; ++k) PyList_SET_ITEM(jl, k, PyLong_FromLong(prob.best_starts[s + k]));
        PyList_SET_ITEM(sched, j, jl);
    }

    PyObject *ret = PyTuple_New(4);
    PyTuple_SET_ITEM(ret, 0, PyBool_FromLong(proven ? 1 : 0));
    PyTuple_SET_ITEM(ret, 1, PyLong_FromLong(prob.best_ub));
    PyTuple_SET_ITEM(ret, 2, PyLong_FromLong(prob.root_lb));
    PyTuple_SET_ITEM(ret, 3, sched);
    return ret;
}

static PyMethodDef methods[] = {
    {"solve_jssp", py_solve_jssp, METH_VARARGS, "Fast C++ exact JSSP branch-and-bound"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_jssp_fast",
    NULL,
    -1,
    methods
};

PyMODINIT_FUNC PyInit__jssp_fast(void) {
    return PyModule_Create(&moduledef);
}
