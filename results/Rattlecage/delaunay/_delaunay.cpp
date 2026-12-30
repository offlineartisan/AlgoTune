#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

static constexpr uint32_t INVALID = 0xFFFFFFFFU;

// Exact-fallback CCW orientation predicate: > 0 if (a, b, c) is CCW, < 0 if CW, 0 if collinear
static inline double orient2d_robust(double ax, double ay, double bx, double by, double cx, double cy) {
    double acx = ax - cx, acy = ay - cy;
    double bcx = bx - cx, bcy = by - cy;
    double detleft = acx * bcy;
    double detright = acy * bcx;
    double det = detleft - detright;
    double detsum = std::abs(detleft) + std::abs(detright);
    if (std::abs(det) > 1e-12 * detsum) return det;
    __float128 qdet = (__float128(ax) - __float128(cx)) * (__float128(by) - __float128(cy))
                    - (__float128(ay) - __float128(cy)) * (__float128(bx) - __float128(cx));
    if (qdet > 0) return 1.0;
    if (qdet < 0) return -1.0;
    return 0.0;
}

// Exact-fallback incircle predicate: > 0 if p is strictly inside circumcircle of CCW triangle (a, b, c)
static inline bool in_circle_ccw(
    double ax, double ay,
    double bx, double by,
    double cx, double cy,
    double px, double py
) {
    double dx = ax - px, dy = ay - py;
    double ex = bx - px, ey = by - py;
    double fx = cx - px, fy = cy - py;

    double ap = dx * dx + dy * dy;
    double bp = ex * ex + ey * ey;
    double cp = fx * fx + fy * fy;

    double t1 = ex * fy - ey * fx;
    double t2 = fx * dy - fy * dx;
    double t3 = dx * ey - dy * ex;
    double det = ap * t1 + bp * t2 + cp * t3;

    double err = 1e-11 * (
        ap * (std::abs(ex * fy) + std::abs(ey * fx)) +
        bp * (std::abs(fx * dy) + std::abs(fy * dx)) +
        cp * (std::abs(dx * ey) + std::abs(dy * ex))
    );
    if (std::abs(det) > err) return det > 0.0;

    __float128 qdx = __float128(ax) - __float128(px), qdy = __float128(ay) - __float128(py);
    __float128 qex = __float128(bx) - __float128(px), qey = __float128(by) - __float128(py);
    __float128 qfx = __float128(cx) - __float128(px), qfy = __float128(cy) - __float128(py);
    __float128 qap = qdx * qdx + qdy * qdy;
    __float128 qbp = qex * qex + qey * qey;
    __float128 qcp = qfx * qfx + qfy * qfy;
    __float128 qdet = qap * (qex * qfy - qey * qfx)
                    + qbp * (qfx * qdy - qfy * qdx)
                    + qcp * (qdx * qey - qdy * qex);
    return qdet > 0;
}

static inline double circumradius2(double ax, double ay, double bx, double by, double cx, double cy) {
    double dx = bx - ax, dy = by - ay;
    double ex = cx - ax, ey = cy - ay;
    double bl = dx * dx + dy * dy;
    double cl = ex * ex + ey * ey;
    double d = 2.0 * (dx * ey - dy * ex);
    if (std::abs(d) < 1e-30) return std::numeric_limits<double>::infinity();
    double x = (ey * bl - dy * cl) / d;
    double y = (dx * cl - ex * bl) / d;
    return x * x + y * y;
}

static inline void circumcenter(double ax, double ay, double bx, double by, double cx, double cy, double& ox, double& oy) {
    double dx = bx - ax, dy = by - ay;
    double ex = cx - ax, ey = cy - ay;
    double bl = dx * dx + dy * dy;
    double cl = ex * ex + ey * ey;
    double d = 2.0 * (dx * ey - dy * ex);
    ox = ax + (ey * bl - dy * cl) / d;
    oy = ay + (dx * cl - ex * bl) / d;
}

// Monotonically increasing pseudo-angle in [0, 1) for CCW direction (0 = +x, 0.25 = +y, 0.5 = -x, 0.75 = -y)
static inline double pseudo_angle_ccw(double dx, double dy) {
    double p = dx / (std::abs(dx) + std::abs(dy));
    return (dy > 0.0 ? 1.0 - p : 3.0 + p) * 0.25;
}

struct Delaunator2D {
    int n;
    const double* coords; // interleaved x0, y0, x1, y1, ...
    std::vector<uint32_t> triangles;
    std::vector<uint32_t> halfedges;
    std::vector<uint32_t> hull_prev;
    std::vector<uint32_t> hull_next;
    std::vector<uint32_t> hull_tri;
    std::vector<uint32_t> hull_hash;
    uint32_t hull_start = 0;
    uint32_t hash_size = 0;
    double cx = 0.0, cy = 0.0;
    std::vector<uint32_t> edge_stack;

    inline double px(uint32_t i) const { return coords[2 * i]; }
    inline double py(uint32_t i) const { return coords[2 * i + 1]; }

    inline uint32_t hash_key(double x, double y) const {
        double a = pseudo_angle_ccw(x - cx, y - cy);
        uint32_t k = (uint32_t)std::floor(a * hash_size);
        return (k >= hash_size) ? (hash_size - 1) : k;
    }

    inline void link(uint32_t a, uint32_t b) {
        halfedges[a] = b;
        if (b != INVALID) halfedges[b] = a;
    }

    inline uint32_t add_triangle(uint32_t i0, uint32_t i1, uint32_t i2, uint32_t a, uint32_t b, uint32_t c) {
        uint32_t t = (uint32_t)triangles.size();
        triangles.push_back(i0);
        triangles.push_back(i1);
        triangles.push_back(i2);
        halfedges.push_back(INVALID);
        halfedges.push_back(INVALID);
        halfedges.push_back(INVALID);
        link(t, a);
        link(t + 1, b);
        link(t + 2, c);
        return t;
    }

    uint32_t legalize(uint32_t a) {
        uint32_t ar = 0;
        edge_stack.clear();
        while (true) {
            uint32_t b = halfedges[a];
            uint32_t a0 = a - (a % 3);
            ar = a0 + (a + 2) % 3;
            if (b == INVALID) {
                if (edge_stack.empty()) break;
                a = edge_stack.back();
                edge_stack.pop_back();
                continue;
            }
            uint32_t b0 = b - (b % 3);
            uint32_t al = a0 + (a + 1) % 3;
            uint32_t bl = b0 + (b + 2) % 3;

            uint32_t p0 = triangles[ar];
            uint32_t pr = triangles[a];
            uint32_t pl = triangles[al];
            uint32_t p1 = triangles[bl];

            // Triangle (p0, pr, pl) is CCW! Test if p1 is inside its circumcircle.
            if (in_circle_ccw(px(p0), py(p0), px(pr), py(pr), px(pl), py(pl), px(p1), py(p1))) {
                triangles[a] = p1;
                triangles[b] = p0;
                uint32_t hbl = halfedges[bl];
                // Edge swapped on the other side of the hull (rare): update hull_tri
                if (hbl == INVALID) {
                    uint32_t e = hull_start;
                    do {
                        if (hull_tri[e] == bl) {
                            hull_tri[e] = a;
                            break;
                        }
                        e = hull_prev[e];
                    } while (e != hull_start);
                }
                link(a, hbl);
                link(b, halfedges[ar]);
                link(ar, bl);

                uint32_t br = b0 + (b + 1) % 3;
                edge_stack.push_back(br);
            } else {
                if (edge_stack.empty()) break;
                a = edge_stack.back();
                edge_stack.pop_back();
            }
        }
        return ar;
    }

    bool run(int n_, const double* coords_) {
        n = n_;
        coords = coords_;
        if (n < 3) return false;

        double min_x = std::numeric_limits<double>::infinity();
        double min_y = std::numeric_limits<double>::infinity();
        double max_x = -std::numeric_limits<double>::infinity();
        double max_y = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < n; ++i) {
            double x = px(i), y = py(i);
            if (x < min_x) min_x = x;
            if (y < min_y) min_y = y;
            if (x > max_x) max_x = x;
            if (y > max_y) max_y = y;
        }
        double mid_x = 0.5 * (min_x + max_x);
        double mid_y = 0.5 * (min_y + max_y);

        // Pick seed point i0 closest to center
        uint32_t i0 = 0;
        double min_d = std::numeric_limits<double>::infinity();
        for (int i = 0; i < n; ++i) {
            double dx = px(i) - mid_x, dy = py(i) - mid_y;
            double d = dx * dx + dy * dy;
            if (d < min_d) { min_d = d; i0 = (uint32_t)i; }
        }
        double i0x = px(i0), i0y = py(i0);

        // Pick i1 closest to i0
        uint32_t i1 = INVALID;
        min_d = std::numeric_limits<double>::infinity();
        for (int i = 0; i < n; ++i) {
            if ((uint32_t)i == i0) continue;
            double dx = px(i) - i0x, dy = py(i) - i0y;
            double d = dx * dx + dy * dy;
            if (d > 0.0 && d < min_d) { min_d = d; i1 = (uint32_t)i; }
        }
        if (i1 == INVALID) return false;
        double i1x = px(i1), i1y = py(i1);

        // Pick i2 minimizing circumradius with (i0, i1)
        uint32_t i2 = INVALID;
        double min_r = std::numeric_limits<double>::infinity();
        for (int i = 0; i < n; ++i) {
            if ((uint32_t)i == i0 || (uint32_t)i == i1) continue;
            double r = circumradius2(i0x, i0y, i1x, i1y, px(i), py(i));
            if (r < min_r) { min_r = r; i2 = (uint32_t)i; }
        }
        if (i2 == INVALID || !std::isfinite(min_r)) return false;
        double i2x = px(i2), i2y = py(i2);

        // Ensure (i0, i1, i2) is CCW
        double ori = orient2d_robust(i0x, i0y, i1x, i1y, i2x, i2y);
        if (ori == 0.0) return false;
        if (ori < 0.0) {
            std::swap(i1, i2);
            std::swap(i1x, i2x);
            std::swap(i1y, i2y);
        }

        circumcenter(i0x, i0y, i1x, i1y, i2x, i2y, cx, cy);

        // Sort points by squared distance from circumcenter (using radix sort on double bits!)
        struct DistIdx { uint64_t key; uint32_t idx; };
        std::vector<DistIdx> order(n), tmp_order(n);
        for (int i = 0; i < n; ++i) {
            double dx = px(i) - cx, dy = py(i) - cy;
            double d = dx * dx + dy * dy;
            uint64_t bits;
            std::memcpy(&bits, &d, sizeof(double));
            order[i] = {bits, (uint32_t)i};
        }
        // 4-pass 16-bit radix sort on non-negative IEEE-754 double bits (bits order == float order!)
        if (n >= 256) {
            uint32_t cnt[4][65536];
            std::memset(cnt, 0, sizeof(cnt));
            for (int i = 0; i < n; ++i) {
                uint64_t k = order[i].key;
                cnt[0][k & 0xFFFFU]++;
                cnt[1][(k >> 16) & 0xFFFFU]++;
                cnt[2][(k >> 32) & 0xFFFFU]++;
                cnt[3][(k >> 48) & 0xFFFFU]++;
            }
            for (int p = 0; p < 4; ++p) {
                uint32_t sum = 0;
                for (int b = 0; b < 65536; ++b) {
                    uint32_t c = cnt[p][b];
                    cnt[p][b] = sum;
                    sum += c;
                }
            }
            DistIdx* src = order.data();
            DistIdx* dst = tmp_order.data();
            for (int p = 0; p < 4; ++p) {
                int sh = p * 16;
                uint32_t* c = cnt[p];
                for (int i = 0; i < n; ++i) {
                    dst[c[(src[i].key >> sh) & 0xFFFFU]++] = src[i];
                }
                std::swap(src, dst);
            }
        } else {
            std::sort(order.begin(), order.end(), [](const DistIdx& a, const DistIdx& b) {
                return a.key < b.key;
            });
        }

        // Initialize hull & hash table
        hash_size = (uint32_t)std::ceil(std::sqrt((double)n));
        if (hash_size < 4) hash_size = 4;
        hull_prev.assign(n, 0);
        hull_next.assign(n, 0);
        hull_tri.assign(n, 0);
        hull_hash.assign(hash_size, INVALID);

        hull_start = i0;
        hull_next[i0] = hull_prev[i2] = i1;
        hull_next[i1] = hull_prev[i0] = i2;
        hull_next[i2] = hull_prev[i1] = i0;

        hull_tri[i0] = 0;
        hull_tri[i1] = 1;
        hull_tri[i2] = 2;

        hull_hash[hash_key(i0x, i0y)] = i0;
        hull_hash[hash_key(i1x, i1y)] = i1;
        hull_hash[hash_key(i2x, i2y)] = i2;

        triangles.clear();
        halfedges.clear();
        triangles.reserve((size_t)(2 * n - 5) * 3);
        halfedges.reserve((size_t)(2 * n - 5) * 3);
        edge_stack.reserve(512);

        add_triangle(i0, i1, i2, INVALID, INVALID, INVALID);

        double xp = std::numeric_limits<double>::quiet_NaN();
        double yp = std::numeric_limits<double>::quiet_NaN();

        for (int k = 0; k < n; ++k) {
            uint32_t i = order[k].idx;
            if (i == i0 || i == i1 || i == i2) continue;
            double x = px(i), y = py(i);
            // Duplicate point check -> fallback to SciPy
            if (k > 0 && std::abs(x - xp) <= 1e-15 && std::abs(y - yp) <= 1e-15) return false;
            xp = x; yp = y;

            // Find visible edge on CCW convex hull using angular hash
            uint32_t start = 0;
            uint32_t key = hash_key(x, y);
            for (uint32_t j = 0; j < hash_size; ++j) {
                start = hull_hash[(key + j) % hash_size];
                if (start != INVALID && start != hull_next[start]) break;
            }
            start = hull_prev[start];
            uint32_t e = start;
            uint32_t q;
            // Visible iff (x, y) is to the RIGHT of directed CCW hull edge (e -> next[e]),
            // i.e., orient2d(e, next[e], p) < 0!
            while (q = hull_next[e], orient2d_robust(px(e), py(e), px(q), py(q), x, y) >= 0.0) {
                e = q;
                if (e == start) {
                    // Point not strictly outside hull (collinear or interior) -> fallback
                    return false;
                }
            }

            // Add first triangle from visible edge e -> q: (e, i, q) is CCW!
            uint32_t t = add_triangle(e, i, q, INVALID, INVALID, hull_tri[e]);
            hull_tri[i] = legalize(t + 2);
            hull_tri[e] = t;

            // Walk forward along hull adding triangles
            uint32_t next_e = hull_next[e];
            while (q = hull_next[next_e], orient2d_robust(px(next_e), py(next_e), px(q), py(q), x, y) < 0.0) {
                t = add_triangle(next_e, i, q, hull_tri[i], INVALID, hull_tri[next_e]);
                hull_tri[i] = legalize(t + 2);
                hull_next[next_e] = next_e; // mark removed
                next_e = q;
            }

            // Walk backward along hull adding triangles
            if (e == start) {
                while (q = hull_prev[e], orient2d_robust(px(q), py(q), px(e), py(e), x, y) < 0.0) {
                    t = add_triangle(q, i, e, INVALID, hull_tri[e], hull_tri[q]);
                    legalize(t + 2);
                    hull_tri[q] = t;
                    hull_next[e] = e; // mark removed
                    e = q;
                }
            }

            // Update hull linked list and hash
            hull_start = hull_prev[i] = e;
            hull_next[e] = hull_prev[next_e] = i;
            hull_next[i] = next_e;

            hull_hash[hash_key(x, y)] = i;
            hull_hash[hash_key(px(e), py(e))] = e;
        }
        return true;
    }
};

static PyObject* py_delaunay2d(PyObject* self, PyObject* arg) {
    PyArrayObject* arr = (PyArrayObject*)PyArray_FROM_OTF(arg, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    if (!arr) return nullptr;
    if (PyArray_NDIM(arr) != 2 || PyArray_DIM(arr, 1) != 2) {
        Py_DECREF(arr);
        Py_RETURN_NONE;
    }
    int n = (int)PyArray_DIM(arr, 0);
    const double* coords = (const double*)PyArray_DATA(arr);

    Delaunator2D del;
    bool ok = del.run(n, coords);
    Py_DECREF(arr);
    if (!ok) Py_RETURN_NONE;

    // Extract hull edges
    std::vector<int32_t> hull_edges;
    hull_edges.reserve(128);
    uint32_t e = del.hull_start;
    int h_cnt = 0;
    do {
        uint32_t nxt = del.hull_next[e];
        hull_edges.push_back((int32_t)e);
        hull_edges.push_back((int32_t)nxt);
        e = nxt;
        if (++h_cnt > n) Py_RETURN_NONE;
    } while (e != del.hull_start);

    // Euler formula check: T == 2*n - 2 - H
    int num_tri = (int)(del.triangles.size() / 3);
    if (num_tri != 2 * n - 2 - h_cnt) {
        Py_RETURN_NONE; // degenerate -> fallback to SciPy
    }

    npy_intp s_dims[2] = { num_tri, 3 };
    PyObject* py_simp = PyArray_SimpleNew(2, s_dims, NPY_INT32);
    std::memcpy(PyArray_DATA((PyArrayObject*)py_simp), del.triangles.data(), (size_t)num_tri * 3 * sizeof(int32_t));

    npy_intp h_dims[2] = { h_cnt, 2 };
    PyObject* py_hull = PyArray_SimpleNew(2, h_dims, NPY_INT32);
    std::memcpy(PyArray_DATA((PyArrayObject*)py_hull), hull_edges.data(), (size_t)h_cnt * 2 * sizeof(int32_t));

    PyObject* out = PyDict_New();
    PyDict_SetItemString(out, "simplices", py_simp);
    PyDict_SetItemString(out, "convex_hull", py_hull);
    Py_DECREF(py_simp);
    Py_DECREF(py_hull);
    return out;
}

static PyMethodDef Methods[] = {
    {"delaunay2d", py_delaunay2d, METH_O, "Fast 2D Delaunator with robust predicates"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef mod = {
    PyModuleDef_HEAD_INIT, "_delaunay", nullptr, -1, Methods
};

} // namespace

PyMODINIT_FUNC PyInit__delaunay(void) {
    import_array();
    return PyModule_Create(&mod);
}
