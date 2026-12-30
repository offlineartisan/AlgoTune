#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

struct RectInput {
    int orig_idx;
    int w;
    int h;
    bool rot;
    int area;
};

struct Placement {
    int orig_idx;
    int x;
    int y;
    bool rotated;
};

struct OrientedRect {
    int orig_idx;
    int w;
    int h;
    bool rotated;
};

/* Fast greedy bottom-left skyline heuristic on a fixed ordered list of oriented rects */
static bool try_greedy_skyline(const OrientedRect *rects, int k, int W, int H, Placement *out) {
    /* Skyline represented as list of (x, y) steps; height is y from x[i] to x[i+1] */
    struct Seg { int x, w, y; };
    Seg sky[64];
    int nseg = 1;
    sky[0] = {0, W, 0};

    for (int i = 0; i < k; i++) {
        int rw = rects[i].w;
        int rh = rects[i].h;
        int best_y = H + 1;
        int best_x = -1;
        int best_idx = -1;

        for (int s = 0; s < nseg; s++) {
            int sx = sky[s].x;
            if (sx + rw > W) break;
            int max_y = sky[s].y;
            int cover = sky[s].w;
            int t = s + 1;
            while (cover < rw && t < nseg) {
                if (sky[t].y > max_y) max_y = sky[t].y;
                cover += sky[t].w;
                t++;
            }
            if (cover >= rw && max_y + rh <= H) {
                if (max_y < best_y || (max_y == best_y && sx < best_x)) {
                    best_y = max_y;
                    best_x = sx;
                    best_idx = s;
                }
            }
        }
        if (best_idx < 0) return false;

        out[i] = {rects[i].orig_idx, best_x, best_y, rects[i].rotated};

        /* Update skyline on [best_x, best_x + rw) to height best_y + rh */
        int new_y = best_y + rh;
        int right_x = best_x + rw;
        Seg nsky[64];
        int nn = 0;
        for (int s = 0; s < nseg; s++) {
            int a = sky[s].x;
            int b = a + sky[s].w;
            if (b <= best_x || a >= right_x) {
                nsky[nn++] = sky[s];
            } else {
                if (a < best_x) {
                    nsky[nn++] = {a, best_x - a, sky[s].y};
                }
                if (a <= best_x) {
                    nsky[nn++] = {best_x, rw, new_y};
                }
                if (b > right_x) {
                    nsky[nn++] = {right_x, b - right_x, sky[s].y};
                }
            }
        }
        /* Merge adjacent segments of equal height */
        nseg = 0;
        for (int s = 0; s < nn; s++) {
            if (nseg > 0 && nsky[nseg - 1].y == nsky[s].y) {
                nsky[nseg - 1].w += nsky[s].w;
            } else {
                nsky[nseg++] = nsky[s];
            }
        }
        memcpy(sky, nsky, (size_t)nseg * sizeof(Seg));
    }
    return true;
}

/* Exact Y-feasibility given fixed x[0..k-1], w[0..k-1], h[0..k-1] using non-decreasing y placement */
static bool solve_y_exact(int k, const int *x, const int *w, const int *h, int H, int *y_out) {
    uint32_t xov[20];
    for (int i = 0; i < k; i++) {
        uint32_t m = 0;
        for (int j = 0; j < k; j++) {
            if (i != j && x[i] < x[j] + w[j] && x[j] < x[i] + w[i]) {
                m |= (1u << j);
            }
        }
        xov[i] = m;
    }

    /* Quick lower bound: any x-interval clique sum of heights must be <= H (already checked in X,
     * and we can solve each connected component of xov independently!) */
    uint32_t all_done = 0;
    for (int start = 0; start < k; start++) {
        if (all_done & (1u << start)) continue;
        /* BFS component */
        int comp[20];
        int nc = 0;
        uint32_t cmask = (1u << start);
        comp[nc++] = start;
        for (int q = 0; q < nc; q++) {
            uint32_t nb = xov[comp[q]] & ~cmask;
            while (nb) {
                int v = __builtin_ctz(nb);
                nb &= nb - 1;
                cmask |= (1u << v);
                comp[nc++] = v;
            }
        }
        all_done |= cmask;
        if (nc == 1) {
            y_out[comp[0]] = 0;
            continue;
        }

        /* Backtrack placing component vertices in non-decreasing y order */
        int y_local[20];
        bool ok = false;

        auto dfs_y = [&](auto &&self, uint32_t rem, int placed_cnt, uint32_t placed_mask) -> bool {
            if (rem == 0) return true;
            /* Check if any remaining rect already cannot fit */
            int min_y[20];
            uint32_t tmp = rem;
            while (tmp) {
                int i = __builtin_ctz(tmp);
                tmp &= tmp - 1;
                int ym = 0;
                uint32_t p = xov[i] & placed_mask;
                while (p) {
                    int j = __builtin_ctz(p);
                    p &= p - 1;
                    int top = y_local[j] + h[j];
                    if (top > ym) ym = top;
                }
                if (ym + h[i] > H) return false;
                min_y[i] = ym;
            }

            /* Try placing each remaining rect next.
             * Dominance: if a remaining rect has no x-overlapping remaining neighbors,
             * placing it now cannot hurt any other rect! */
            tmp = rem;
            while (tmp) {
                int i = __builtin_ctz(tmp);
                tmp &= tmp - 1;
                if ((xov[i] & rem) == 0) {
                    y_local[i] = min_y[i];
                    return self(self, rem ^ (1u << i), placed_cnt + 1, placed_mask | (1u << i));
                }
            }

            /* Pick remaining rect with smallest min_y to try first, or branch on all in rem
             * Wait: in non-decreasing y order, at least one rect in rem achieves the global minimum y
             * among rem; we can branch on which rect i in rem goes first!
             * Even stronger: if we restrict to a single maximal x-clique containing a vertex with max height,
             * one of those clique members MUST be lowest among the clique -> pick vertex v in rem with
             * most remaining x-neighbors? Actually in a clique C of x-overlapping rects, one of C must be placed
             * before all others in C! No, another rect outside C might need to be placed before C's lowest.
             * Branching on all i in rem (ordered by min_y) is 100% exact and tiny for nc <= 8! */
            int order[20], no = 0;
            tmp = rem;
            while (tmp) {
                int i = __builtin_ctz(tmp);
                tmp &= tmp - 1;
                order[no++] = i;
            }
            for (int a = 1; a < no; a++) {
                int key = order[a], b = a - 1;
                while (b >= 0 && min_y[order[b]] > min_y[key]) { order[b + 1] = order[b]; b--; }
                order[b + 1] = key;
            }

            /* Additional exact pruning: if rect i has min_y[i] == 0 and for every remaining neighbor j
             * of i, min_y[j] + h[j] + h[i] <= H... no need, nc <= 8 is microseconds! */
            for (int idx = 0; idx < no; idx++) {
                int i = order[idx];
                y_local[i] = min_y[i];
                if (self(self, rem ^ (1u << i), placed_cnt + 1, placed_mask | (1u << i))) {
                    return true;
                }
            }
            return false;
        };

        ok = dfs_y(dfs_y, cmask, 0, 0);
        if (!ok) return false;
        for (int q = 0; q < nc; q++) {
            y_out[comp[q]] = y_local[comp[q]];
        }
    }
    return true;
}

/* Exact X-then-Y decision for k fixed-orientation rectangles */
static bool pack_fixed_orientations(const OrientedRect *rects, int k, int W, int H, Placement *out) {
    /* Quick feasibility check */
    int w[20], h[20];
    int sym_idx = 0;
    for (int i = 0; i < k; i++) {
        w[i] = rects[i].w;
        h[i] = rects[i].h;
        if (w[i] > W || h[i] > H) return false;
        if (w[i] > w[sym_idx] || (w[i] == w[sym_idx] && h[i] > h[sym_idx])) sym_idx = i;
    }

    int x[20], y[20];
    /* Maintain 1D canonical x-coordinates in non-decreasing order.
     * State: placed_mask, last_x, and active right-ends (sorted candidate x positions >= last_x). */
    auto dfs_x = [&](auto &&self, uint32_t rem, int last_x, int placed_cnt,
                     const int *placed_ids) -> bool {
        if (rem == 0) {
            if (solve_y_exact(k, x, w, h, H, y)) {
                for (int i = 0; i < k; i++) {
                    out[i] = {rects[i].orig_idx, x[i], y[i], rects[i].rotated};
                }
                return true;
            }
            return false;
        }

        /* Collect unique canonical x >= last_x: {0 (if last_x==0)} U {x[j] + w[j] for placed j} */
        int cands[24];
        int nc = 0;
        if (last_x == 0) cands[nc++] = 0;
        for (int p = 0; p < placed_cnt; p++) {
            int j = placed_ids[p];
            int cx = x[j] + w[j];
            if (cx >= last_x && cx < W) {
                bool dup = false;
                for (int c = 0; c < nc; c++) if (cands[c] == cx) { dup = true; break; }
                if (!dup) cands[nc++] = cx;
            }
        }
        std::sort(cands, cands + nc);

        /* Compute current vertical height usage at each cand x and check 1D bound */
        for (int ci = 0; ci < nc; ci++) {
            int cx = cands[ci];
            int used_h = 0;
            for (int p = 0; p < placed_cnt; p++) {
                int j = placed_ids[p];
                if (x[j] <= cx && cx < x[j] + w[j]) used_h += h[j];
            }

            /* Try placing any remaining rect i at x[i] = cx */
            uint32_t tmp = rem;
            while (tmp) {
                int i = __builtin_ctz(tmp);
                tmp &= tmp - 1;
                if (cx + w[i] > W) continue;
                /* Horizontal mirror symmetry on sym_idx */
                if (i == sym_idx && 2 * cx + w[i] > W) continue;
                /* Tie-breaking for equal x: enforce strictly increasing index at same cx */
                if (cx == last_x && placed_cnt > 0 && x[placed_ids[placed_cnt - 1]] == cx && i < placed_ids[placed_cnt - 1]) {
                    continue;
                }
                /* Identical (w, h) symmetry breaking */
                bool skip_sym = false;
                for (int p = 0; p < placed_cnt; p++) {
                    int j = placed_ids[p];
                    if (w[j] == w[i] && h[j] == h[i] && j > i) {
                        skip_sym = true;
                        break;
                    }
                }
                if (skip_sym) continue;

                /* Check 1D vertical height constraint on [cx, cx + w[i]) */
                if (used_h + h[i] > H) continue;
                bool h_ok = true;
                /* Check at all existing x_j inside (cx, cx + w[i]) — wait, all placed x_j <= cx!
                 * Since all placed j have x[j] <= cx, the set of placed rectangles overlapping
                 * any point t in [cx, cx + w[i]) is a SUBSET of those active at cx!
                 * Therefore used_h + h[i] <= H at cx guarantees height <= H across ALL of [cx, cx + w[i])! */
                if (!h_ok) continue;

                x[i] = cx;
                int next_placed[20];
                memcpy(next_placed, placed_ids, (size_t)placed_cnt * sizeof(int));
                next_placed[placed_cnt] = i;
                if (self(self, rem ^ (1u << i), cx, placed_cnt + 1, next_placed)) {
                    return true;
                }
            }
        }
        return false;
    };

    int empty_ids[20];
    return dfs_x(dfs_x, (1u << k) - 1u, 0, 0, empty_ids);
}

/* Try to pack a subset of k rectangles (allowing rotations) */
static bool can_pack_subset(const RectInput *sub, int k, int W, int H, Placement *out) {
    /* 1. Try fast greedy skyline with a few orientation/ordering heuristics */
    OrientedRect orects[20];
    for (int mode = 0; mode < 4; mode++) {
        bool ok_all = true;
        for (int i = 0; i < k; i++) {
            int w = sub[i].w, h = sub[i].h;
            bool rot = false;
            if (sub[i].rot && w != h) {
                bool fit0 = (w <= W && h <= H);
                bool fit1 = (h <= W && w <= H);
                if (!fit0 && !fit1) { ok_all = false; break; }
                if (!fit0) rot = true;
                else if (!fit1) rot = false;
                else {
                    if (mode == 0) rot = (w < h);       /* wider */
                    else if (mode == 1) rot = (w > h);  /* taller */
                    else if (mode == 2) rot = false;
                    else rot = true;
                }
            } else {
                if (w > W || h > H) { ok_all = false; break; }
            }
            orects[i] = {sub[i].orig_idx, rot ? h : w, rot ? w : h, rot};
        }
        if (!ok_all) continue;
        /* Sort by descending height then descending width */
        std::sort(orects, orects + k, [](const OrientedRect &a, const OrientedRect &b) {
            if (a.h != b.h) return a.h > b.h;
            return a.w > b.w;
        });
        if (try_greedy_skyline(orects, k, W, H, out)) return true;
        /* Sort by descending area */
        std::sort(orects, orects + k, [](const OrientedRect &a, const OrientedRect &b) {
            return a.w * a.h > b.w * b.h;
        });
        if (try_greedy_skyline(orects, k, W, H, out)) return true;
    }

    /* 2. Exact search over all feasible orientations of this subset */
    int rot_indices[20];
    int n_rot = 0;
    OrientedRect base[20];
    for (int i = 0; i < k; i++) {
        bool fit0 = (sub[i].w <= W && sub[i].h <= H);
        bool fit1 = (sub[i].rot && sub[i].w != sub[i].h && sub[i].h <= W && sub[i].w <= H);
        if (!fit0 && !fit1) return false;
        if (fit0 && fit1) {
            base[i] = {sub[i].orig_idx, sub[i].w, sub[i].h, false};
            rot_indices[n_rot++] = i;
        } else if (fit0) {
            base[i] = {sub[i].orig_idx, sub[i].w, sub[i].h, false};
        } else {
            base[i] = {sub[i].orig_idx, sub[i].h, sub[i].w, true};
        }
    }

    uint32_t total_orient = 1u << n_rot;
    for (uint32_t om = 0; om < total_orient; om++) {
        OrientedRect cur[20];
        memcpy(cur, base, (size_t)k * sizeof(OrientedRect));
        for (int r = 0; r < n_rot; r++) {
            if (om & (1u << r)) {
                int idx = rot_indices[r];
                std::swap(cur[idx].w, cur[idx].h);
                cur[idx].rotated = true;
            }
        }
        /* Try greedy first for this orientation */
        OrientedRect tmp[20];
        memcpy(tmp, cur, (size_t)k * sizeof(OrientedRect));
        std::sort(tmp, tmp + k, [](const OrientedRect &a, const OrientedRect &b) {
            if (a.h != b.h) return a.h > b.h;
            return a.w > b.w;
        });
        if (try_greedy_skyline(tmp, k, W, H, out)) return true;

        /* Exact X-then-Y check */
        if (pack_fixed_orientations(cur, k, W, H, out)) return true;
    }
    return false;
}

static PyObject *solve_rectpack(PyObject *self, PyObject *args) {
    int W, H;
    PyObject *rects_obj;
    if (!PyArg_ParseTuple(args, "iiO", &W, &H, &rects_obj)) return NULL;

    PyObject *seq = PySequence_Fast(rects_obj, "rectangles");
    if (!seq) return NULL;
    Py_ssize_t n_raw = PySequence_Fast_GET_SIZE(seq);
    if (n_raw > 16) {
        Py_DECREF(seq);
        Py_RETURN_NONE; /* fallback to CP-SAT for large n */
    }

    std::vector<RectInput> items;
    items.reserve((size_t)n_raw);
    PyObject **ritems = PySequence_Fast_ITEMS(seq);
    for (Py_ssize_t i = 0; i < n_raw; i++) {
        PyObject *r = PySequence_Fast(ritems[i], "rect");
        if (!r) { Py_DECREF(seq); return NULL; }
        PyObject **f = PySequence_Fast_ITEMS(r);
        int w = (int)PyLong_AsLong(f[0]);
        int h = (int)PyLong_AsLong(f[1]);
        bool rot = PyObject_IsTrue(f[2]) != 0;
        Py_DECREF(r);
        bool fit0 = (w <= W && h <= H);
        bool fit1 = (rot && h <= W && w <= H);
        if (fit0 || fit1) {
            items.push_back({(int)i, w, h, rot, w * h});
        }
    }
    Py_DECREF(seq);

    int n = (int)items.size();
    if (n == 0) return PyList_New(0);

    /* Sort by ascending area so smallest-area subsets come first */
    std::sort(items.begin(), items.end(), [](const RectInput &a, const RectInput &b) {
        return a.area < b.area;
    });

    int64_t container_area = (int64_t)W * (int64_t)H;
    int k_max = 0;
    int64_t acc = 0;
    for (int i = 0; i < n; i++) {
        if (acc + items[i].area <= container_area) {
            acc += items[i].area;
            k_max++;
        } else {
            break;
        }
    }

    Placement best_sol[20];
    int best_k = 0;

    for (int k = k_max; k >= 1; k--) {
        /* Collect all subsets of size k with sum(area) <= W * H */
        struct SubEntry {
            uint32_t mask;
            int64_t area;
        };
        std::vector<SubEntry> subs;

        auto gen = [&](auto &&self, int start, int left, uint32_t mask, int64_t area) -> void {
            if (left == 0) {
                subs.push_back({mask, area});
                return;
            }
            /* Min possible remaining area check */
            if (start + left > n) return;
            int64_t min_add = 0;
            for (int j = 0; j < left; j++) min_add += items[start + j].area;
            if (area + min_add > container_area) return;

            for (int i = start; i <= n - left; i++) {
                if (area + items[i].area > container_area) break;
                self(self, i + 1, left - 1, mask | (1u << i), area + items[i].area);
            }
        };
        gen(gen, 0, k, 0u, 0);

        std::sort(subs.begin(), subs.end(), [](const SubEntry &a, const SubEntry &b) {
            return a.area < b.area;
        });

        bool found = false;
        for (const auto &se : subs) {
            RectInput sub[20];
            int idx = 0;
            uint32_t m = se.mask;
            while (m) {
                int i = __builtin_ctz(m);
                m &= m - 1;
                sub[idx++] = items[i];
            }
            if (can_pack_subset(sub, k, W, H, best_sol)) {
                best_k = k;
                found = true;
                break;
            }
        }
        if (found) break;
    }

    PyObject *out = PyList_New(best_k);
    if (!out) return NULL;
    for (int i = 0; i < best_k; i++) {
        PyObject *tup = PyTuple_New(4);
        PyTuple_SET_ITEM(tup, 0, PyLong_FromLong(best_sol[i].orig_idx));
        PyTuple_SET_ITEM(tup, 1, PyLong_FromLong(best_sol[i].x));
        PyTuple_SET_ITEM(tup, 2, PyLong_FromLong(best_sol[i].y));
        PyTuple_SET_ITEM(tup, 3, PyBool_FromLong(best_sol[i].rotated ? 1 : 0));
        PyList_SET_ITEM(out, i, tup);
    }
    return out;
}

static PyMethodDef methods[] = {
    {"solve_rectpack", solve_rectpack, METH_VARARGS, "Fast exact 2D rectangle packing"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_rectpack_ext",
    NULL,
    -1,
    methods
};

PyMODINIT_FUNC PyInit__rectpack_ext(void) {
    return PyModule_Create(&moduledef);
}
