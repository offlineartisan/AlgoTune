#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <vector>
#include <cstdint>
#include <algorithm>
#include <cstring>

struct Cell {
    int r, c;
    int rseg, cseg, d1seg, d2seg;
};

struct SolverState {
    int R, C, D1, D2;
    std::vector<std::vector<Cell>> row_cells;
    std::vector<uint8_t> r_used, c_used, d1_used, d2_used;
    std::vector<int> cur_sol_r, cur_sol_c;
    std::vector<int> best_sol_r, best_sol_c;
    int best_count;
    long long nodes;
    long long node_limit;
    bool aborted;

    // For fast bitmask upper bound when C, D1, D2 <= 64
    bool use_u64;
    uint64_t c_mask_used, d1_mask_used, d2_mask_used;

    // Pre-allocated scratch for MRV per depth
    void dfs(int placed) {
        if (aborted) return;
        if (++nodes > node_limit) {
            aborted = true;
            return;
        }
        if (placed > best_count) {
            best_count = placed;
            best_sol_r = cur_sol_r;
            best_sol_c = cur_sol_c;
        }

        // Compute upper bound & find MRV row-segment
        int avail_r = 0;
        int best_r = -1;
        int min_opts = 1000000;

        uint64_t cm = 0, d1m = 0, d2m = 0;
        int c_cnt = 0, d1_cnt = 0, d2_cnt = 0;

        if (use_u64) {
            for (int r = 0; r < R; ++r) {
                if (r_used[r]) continue;
                int opts = 0;
                const auto& cells = row_cells[r];
                for (const auto& cell : cells) {
                    if (!((c_mask_used >> cell.cseg) & 1ULL) &&
                        !((d1_mask_used >> cell.d1seg) & 1ULL) &&
                        !((d2_mask_used >> cell.d2seg) & 1ULL)) {
                        ++opts;
                        cm |= (1ULL << cell.cseg);
                        d1m |= (1ULL << cell.d1seg);
                        d2m |= (1ULL << cell.d2seg);
                    }
                }
                if (opts > 0) {
                    ++avail_r;
                    if (opts < min_opts) {
                        min_opts = opts;
                        best_r = r;
                    }
                }
            }
            c_cnt = __builtin_popcountll(cm);
            d1_cnt = __builtin_popcountll(d1m);
            d2_cnt = __builtin_popcountll(d2m);
            int ub = std::min(std::min(avail_r, c_cnt), std::min(d1_cnt, d2_cnt));
            if (placed + ub <= best_count) return;
        } else {
            for (int r = 0; r < R; ++r) {
                if (r_used[r]) continue;
                int opts = 0;
                const auto& cells = row_cells[r];
                for (const auto& cell : cells) {
                    if (!c_used[cell.cseg] && !d1_used[cell.d1seg] && !d2_used[cell.d2seg]) {
                        ++opts;
                    }
                }
                if (opts > 0) {
                    ++avail_r;
                    if (opts < min_opts) {
                        min_opts = opts;
                        best_r = r;
                    }
                }
            }
            if (placed + avail_r <= best_count) return;
        }

        if (best_r == -1) return;

        r_used[best_r] = 1;
        const auto& cells = row_cells[best_r];

        if (use_u64) {
            for (const auto& cell : cells) {
                uint64_t cb = 1ULL << cell.cseg;
                uint64_t d1b = 1ULL << cell.d1seg;
                uint64_t d2b = 1ULL << cell.d2seg;
                if (!(c_mask_used & cb) && !(d1_mask_used & d1b) && !(d2_mask_used & d2b)) {
                    c_mask_used |= cb;
                    d1_mask_used |= d1b;
                    d2_mask_used |= d2b;
                    cur_sol_r.push_back(cell.r);
                    cur_sol_c.push_back(cell.c);
                    dfs(placed + 1);
                    cur_sol_r.pop_back();
                    cur_sol_c.pop_back();
                    c_mask_used &= ~cb;
                    d1_mask_used &= ~d1b;
                    d2_mask_used &= ~d2b;
                    if (aborted) { r_used[best_r] = 0; return; }
                }
            }
        } else {
            for (const auto& cell : cells) {
                if (!c_used[cell.cseg] && !d1_used[cell.d1seg] && !d2_used[cell.d2seg]) {
                    c_used[cell.cseg] = 1;
                    d1_used[cell.d1seg] = 1;
                    d2_used[cell.d2seg] = 1;
                    cur_sol_r.push_back(cell.r);
                    cur_sol_c.push_back(cell.c);
                    dfs(placed + 1);
                    cur_sol_r.pop_back();
                    cur_sol_c.pop_back();
                    c_used[cell.cseg] = 0;
                    d1_used[cell.d1seg] = 0;
                    d2_used[cell.d2seg] = 0;
                    if (aborted) { r_used[best_r] = 0; return; }
                }
            }
        }

        // Branch: skip best_r (only if remaining avail_r - 1 can still beat best_count)
        if (placed + avail_r - 1 > best_count) {
            dfs(placed);
        }
        r_used[best_r] = 0;
    }
};

static PyObject* solve_queens(PyObject* self, PyObject* args) {
    PyObject* board_obj;
    long long node_limit = 5000000;
    if (!PyArg_ParseTuple(args, "O|L", &board_obj, &node_limit)) return NULL;

    PyArrayObject* arr = (PyArrayObject*)PyArray_FROM_OTF(board_obj, NPY_BOOL, NPY_ARRAY_C_CONTIGUOUS);
    if (!arr) return NULL;
    if (PyArray_NDIM(arr) != 2) {
        Py_DECREF(arr);
        PyErr_SetString(PyExc_ValueError, "Board must be 2D");
        return NULL;
    }
    int n = (int)PyArray_DIM(arr, 0);
    int m = (int)PyArray_DIM(arr, 1);
    const uint8_t* obs = (const uint8_t*)PyArray_DATA(arr);

    std::vector<int> rseg(n * m, -1), cseg(n * m, -1), d1seg(n * m, -1), d2seg(n * m, -1);
    int R = 0, C = 0, D1 = 0, D2 = 0;

    // Row segments
    for (int r = 0; r < n; ++r) {
        int cur = -1;
        for (int c = 0; c < m; ++c) {
            if (obs[r * m + c]) { cur = -1; }
            else {
                if (cur == -1) cur = R++;
                rseg[r * m + c] = cur;
            }
        }
    }
    // Col segments
    for (int c = 0; c < m; ++c) {
        int cur = -1;
        for (int r = 0; r < n; ++r) {
            if (obs[r * m + c]) { cur = -1; }
            else {
                if (cur == -1) cur = C++;
                cseg[r * m + c] = cur;
            }
        }
    }
    // Main diagonals (r - c = const)
    for (int d = -(m - 1); d <= n - 1; ++d) {
        int cur = -1;
        int r0 = std::max(0, d);
        int r1 = std::min(n - 1, m - 1 + d);
        for (int r = r0; r <= r1; ++r) {
            int c = r - d;
            if (obs[r * m + c]) { cur = -1; }
            else {
                if (cur == -1) cur = D1++;
                d1seg[r * m + c] = cur;
            }
        }
    }
    // Anti diagonals (r + c = const)
    for (int s = 0; s <= n + m - 2; ++s) {
        int cur = -1;
        int r0 = std::max(0, s - (m - 1));
        int r1 = std::min(n - 1, s);
        for (int r = r0; r <= r1; ++r) {
            int c = s - r;
            if (obs[r * m + c]) { cur = -1; }
            else {
                if (cur == -1) cur = D2++;
                d2seg[r * m + c] = cur;
            }
        }
    }

    // If C < R, swap roles of row and col segments for tighter branching
    bool transpose_segs = (C < R);
    SolverState st;
    st.R = transpose_segs ? C : R;
    st.C = transpose_segs ? R : C;
    st.D1 = D1;
    st.D2 = D2;
    st.row_cells.resize(st.R);
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < m; ++c) {
            if (!obs[r * m + c]) {
                int rs = transpose_segs ? cseg[r * m + c] : rseg[r * m + c];
                int cs = transpose_segs ? rseg[r * m + c] : cseg[r * m + c];
                st.row_cells[rs].push_back({r, c, rs, cs, d1seg[r * m + c], d2seg[r * m + c]});
            }
        }
    }
    Py_DECREF(arr);

    st.r_used.assign(st.R, 0);
    st.c_used.assign(st.C, 0);
    st.d1_used.assign(st.D1, 0);
    st.d2_used.assign(st.D2, 0);
    st.best_count = 0;
    st.nodes = 0;
    st.node_limit = node_limit;
    st.aborted = false;
    st.use_u64 = (st.C <= 64 && st.D1 <= 64 && st.D2 <= 64);
    st.c_mask_used = 0;
    st.d1_mask_used = 0;
    st.d2_mask_used = 0;

    // Fast greedy warm start: pick row-segments in increasing size order, placing square with min conflicts
    {
        std::vector<int> order(st.R);
        for (int i = 0; i < st.R; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return st.row_cells[a].size() < st.row_cells[b].size();
        });
        std::vector<uint8_t> cu(st.C, 0), d1u(st.D1, 0), d2u(st.D2, 0);
        for (int rs : order) {
            for (const auto& cell : st.row_cells[rs]) {
                if (!cu[cell.cseg] && !d1u[cell.d1seg] && !d2u[cell.d2seg]) {
                    cu[cell.cseg] = d1u[cell.d1seg] = d2u[cell.d2seg] = 1;
                    st.best_sol_r.push_back(cell.r);
                    st.best_sol_c.push_back(cell.c);
                    break;
                }
            }
        }
        st.best_count = (int)st.best_sol_r.size();
    }

    st.dfs(0);

    if (st.aborted) {
        Py_RETURN_NONE;
    }

    PyObject* res = PyList_New(st.best_count);
    for (int i = 0; i < st.best_count; ++i) {
        PyObject* tup = PyTuple_New(2);
        PyTuple_SET_ITEM(tup, 0, PyLong_FromLong(st.best_sol_r[i]));
        PyTuple_SET_ITEM(tup, 1, PyLong_FromLong(st.best_sol_c[i]));
        PyList_SET_ITEM(res, i, tup);
    }
    return res;
}

static PyMethodDef Methods[] = {
    {"solve_queens", solve_queens, METH_VARARGS, "Exact bitmask B&B solver for Queens with Obstacles."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_queens_with_obstacles_ext",
    NULL,
    -1,
    Methods
};

PyMODINIT_FUNC PyInit__queens_with_obstacles_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
