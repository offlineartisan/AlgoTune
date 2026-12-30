#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

/* Fast 2D Delaunator + Voronoi Dual Extraction.
 * Falls back (returns None) on degenerate/cocircular/tiny point sets so ScipyVoronoi handles exact coplanar merging. */

static inline double dist2(double ax, double ay, double bx, double by) {
    double dx = ax - bx;
    double dy = ay - by;
    return dx * dx + dy * dy;
}

/* Returns > 0 if (a, b, c) is clockwise (wait: standard Delaunator uses orient2d < 0 for CCW) */
static inline double orient2d(double ax, double ay, double bx, double by, double cx, double cy) {
    return (ay - cy) * (bx - cx) - (ax - cx) * (by - cy);
}

static inline bool in_circle(double ax, double ay, double bx, double by,
                             double cx, double cy, double px, double py) {
    double dx = ax - px;
    double dy = ay - py;
    double ex = bx - px;
    double ey = by - py;
    double fx = cx - px;
    double fy = cy - py;

    double ap = dx * dx + dy * dy;
    double bp = ex * ex + ey * ey;
    double cp = fx * fx + fy * fy;

    return (dx * (ey * cp - bp * fy) -
            dy * (ex * cp - bp * fx) +
            ap * (ex * fy - ey * fx)) < 0.0;
}

static inline double circumradius2(double ax, double ay, double bx, double by, double cx, double cy) {
    double dx = bx - ax;
    double dy = by - ay;
    double ex = cx - ax;
    double ey = cy - ay;
    double bl = dx * dx + dy * dy;
    double cl = ex * ex + ey * ey;
    double d = 0.5 / (dx * ey - dy * ex);
    double x = (ey * bl - dy * cl) * d;
    double y = (dx * cl - ex * bl) * d;
    return x * x + y * y;
}

static inline bool circumcenter(double ax, double ay, double bx, double by, double cx, double cy,
                                double &ox, double &oy) {
    double dx = bx - ax;
    double dy = by - ay;
    double ex = cx - ax;
    double ey = cy - ay;
    double det = dx * ey - dy * ex;
    if (std::fabs(det) < 1e-24) return false;
    double bl = dx * dx + dy * dy;
    double cl = ex * ex + ey * ey;
    double d = 0.5 / det;
    ox = ax + (ey * bl - dy * cl) * d;
    oy = ay + (dx * cl - ex * bl) * d;
    return std::isfinite(ox) && std::isfinite(oy);
}

static inline double pseudo_angle(double dx, double dy) {
    double p = dx / (std::fabs(dx) + std::fabs(dy));
    return (dy > 0.0 ? 3.0 - p : 1.0 + p) * 0.25; /* [0..1) */
}

static PyObject *fast_voronoi(PyObject *self, PyObject *args) {
    PyObject *pts_obj;
    if (!PyArg_ParseTuple(args, "O", &pts_obj)) return NULL;

    PyArrayObject *pts_arr = (PyArrayObject *)PyArray_FROM_OTF(pts_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    if (!pts_arr) return NULL;
    if (PyArray_NDIM(pts_arr) != 2 || PyArray_DIM(pts_arr, 1) != 2) {
        Py_DECREF(pts_arr);
        Py_RETURN_NONE;
    }

    int n = (int)PyArray_DIM(pts_arr, 0);
    if (n < 20) {
        Py_DECREF(pts_arr);
        Py_RETURN_NONE;
    }

    const double *coords = (const double *)PyArray_DATA(pts_arr);

    /* Bounding box */
    double min_x = coords[0], max_x = coords[0];
    double min_y = coords[1], max_y = coords[1];
    for (int i = 1; i < n; i++) {
        double x = coords[2 * i];
        double y = coords[2 * i + 1];
        if (x < min_x) min_x = x;
        if (x > max_x) max_x = x;
        if (y < min_y) min_y = y;
        if (y > max_y) max_y = y;
    }
    double scale2 = (max_x - min_x) * (max_x - min_x) + (max_y - min_y) * (max_y - min_y);
    if (scale2 <= 1e-24) {
        Py_DECREF(pts_arr);
        Py_RETURN_NONE;
    }
    double cx0 = 0.5 * (min_x + max_x);
    double cy0 = 0.5 * (min_y + max_y);

    /* Pick seed i0 closest to bbox center */
    int i0 = 0;
    double min_d = std::numeric_limits<double>::infinity();
    for (int i = 0; i < n; i++) {
        double d = dist2(cx0, cy0, coords[2 * i], coords[2 * i + 1]);
        if (d < min_d) { min_d = d; i0 = i; }
    }
    double i0x = coords[2 * i0], i0y = coords[2 * i0 + 1];

    /* Pick i1 closest to i0 */
    int i1 = -1;
    min_d = std::numeric_limits<double>::infinity();
    for (int i = 0; i < n; i++) {
        if (i == i0) continue;
        double d = dist2(i0x, i0y, coords[2 * i], coords[2 * i + 1]);
        if (d > 0.0 && d < min_d) { min_d = d; i1 = i; }
    }
    if (i1 < 0) { Py_DECREF(pts_arr); Py_RETURN_NONE; }
    double i1x = coords[2 * i1], i1y = coords[2 * i1 + 1];

    /* Pick i2 minimizing circumradius with (i0, i1) */
    int i2 = -1;
    double min_r = std::numeric_limits<double>::infinity();
    for (int i = 0; i < n; i++) {
        if (i == i0 || i == i1) continue;
        double r = circumradius2(i0x, i0y, i1x, i1y, coords[2 * i], coords[2 * i + 1]);
        if (r < min_r) { min_r = r; i2 = i; }
    }
    if (i2 < 0 || !std::isfinite(min_r)) { Py_DECREF(pts_arr); Py_RETURN_NONE; }
    double i2x = coords[2 * i2], i2y = coords[2 * i2 + 1];

    /* Orient seed triangle */
    if (orient2d(i0x, i0y, i1x, i1y, i2x, i2y) < 0.0) {
        std::swap(i1, i2);
        std::swap(i1x, i2x);
        std::swap(i1y, i2y);
    }

    double center_x, center_y;
    if (!circumcenter(i0x, i0y, i1x, i1y, i2x, i2y, center_x, center_y)) {
        Py_DECREF(pts_arr);
        Py_RETURN_NONE;
    }

    /* Sort points by distance to seed circumcenter */
    struct DistIdx { double d; int idx; };
    std::vector<DistIdx> order(n);
    for (int i = 0; i < n; i++) {
        order[i] = {dist2(coords[2 * i], coords[2 * i + 1], center_x, center_y), i};
    }
    std::sort(order.begin(), order.end(), [](const DistIdx &a, const DistIdx &b) {
        return a.d < b.d;
    });

    /* Check for duplicate points -> fallback */
    for (int k = 1; k < n; k++) {
        if (order[k].d == order[k - 1].d) {
            int a = order[k].idx, b = order[k - 1].idx;
            if (dist2(coords[2 * a], coords[2 * a + 1], coords[2 * b], coords[2 * b + 1]) <= 1e-24 * scale2) {
                Py_DECREF(pts_arr);
                Py_RETURN_NONE;
            }
        }
    }

    /* Delaunator data structures */
    int max_tris = 2 * n - 5;
    if (max_tris < 1) max_tris = 1;
    std::vector<int> triangles;
    triangles.reserve((size_t)(max_tris * 3));
    std::vector<int> halfedges;
    halfedges.reserve((size_t)(max_tris * 3));

    int hash_size = (int)std::ceil(std::sqrt((double)n));
    if (hash_size < 4) hash_size = 4;
    std::vector<int> hull_prev(n, -1);
    std::vector<int> hull_next(n, -1);
    std::vector<int> hull_tri(n, -1);
    std::vector<int> hull_hash(hash_size, -1);
    std::vector<int> edge_stack;
    edge_stack.reserve(512);

    auto hash_key = [&](double x, double y) -> int {
        int k = (int)std::floor(pseudo_angle(x - center_x, y - center_y) * hash_size);
        if (k < 0) k = 0;
        if (k >= hash_size) k = hash_size - 1;
        return k;
    };

    auto link = [&](int a, int b) {
        halfedges[a] = b;
        if (b != -1) halfedges[b] = a;
    };

    auto add_triangle = [&](int a, int b, int c, int ha, int hb, int hc) -> int {
        int t = (int)triangles.size();
        triangles.push_back(a);
        triangles.push_back(b);
        triangles.push_back(c);
        halfedges.push_back(-1);
        halfedges.push_back(-1);
        halfedges.push_back(-1);
        link(t, ha);
        link(t + 1, hb);
        link(t + 2, hc);
        return t;
    };

    int hull_start = i0;
    hull_next[i0] = hull_prev[i2] = i1;
    hull_next[i1] = hull_prev[i0] = i2;
    hull_next[i2] = hull_prev[i1] = i0;
    hull_tri[i0] = 0;
    hull_tri[i1] = 1;
    hull_tri[i2] = 2;

    hull_hash[hash_key(i0x, i0y)] = i0;
    hull_hash[hash_key(i1x, i1y)] = i1;
    hull_hash[hash_key(i2x, i2y)] = i2;

    add_triangle(i0, i1, i2, -1, -1, -1);

    auto legalize = [&](int a) -> int {
        edge_stack.clear();
        int ar = 0;
        while (true) {
            int b = halfedges[a];
            int a0 = a - (a % 3);
            ar = a0 + ((a + 2) % 3);
            if (b == -1) {
                if (edge_stack.empty()) break;
                a = edge_stack.back();
                edge_stack.pop_back();
                continue;
            }
            int b0 = b - (b % 3);
            int al = a0 + ((a + 1) % 3);
            int bl = b0 + ((b + 2) % 3);

            int p0 = triangles[ar];
            int pr = triangles[a];
            int pl = triangles[al];
            int p1 = triangles[bl];

            bool illegal = in_circle(
                coords[2 * p0], coords[2 * p0 + 1],
                coords[2 * pr], coords[2 * pr + 1],
                coords[2 * pl], coords[2 * pl + 1],
                coords[2 * p1], coords[2 * p1 + 1]
            );

            if (illegal) {
                triangles[a] = p1;
                triangles[b] = p0;
                int hbl = halfedges[bl];
                if (hbl == -1) {
                    int e = hull_start;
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
                int br = b0 + ((b + 1) % 3);
                edge_stack.push_back(br);
            } else {
                if (edge_stack.empty()) break;
                a = edge_stack.back();
                edge_stack.pop_back();
            }
        }
        return ar;
    };

    double xp = std::numeric_limits<double>::quiet_NaN();
    double yp = std::numeric_limits<double>::quiet_NaN();

    for (int k = 0; k < n; k++) {
        int i = order[k].idx;
        if (i == i0 || i == i1 || i == i2) continue;
        double x = coords[2 * i];
        double y = coords[2 * i + 1];
        if (k > 0 && std::fabs(x - xp) <= 1e-14 && std::fabs(y - yp) <= 1e-14) {
            Py_DECREF(pts_arr);
            Py_RETURN_NONE;
        }
        xp = x; yp = y;

        /* Find visible edge on convex hull */
        int start = 0;
        int key = hash_key(x, y);
        for (int j = 0; j < hash_size; j++) {
            start = hull_hash[(key + j) % hash_size];
            if (start != -1 && start != hull_next[start]) break;
        }
        start = hull_prev[start];
        int e = start;
        int q;
        while (true) {
            q = hull_next[e];
            if (orient2d(x, y, coords[2 * e], coords[2 * e + 1], coords[2 * q], coords[2 * q + 1]) < 0.0) {
                break;
            }
            e = q;
            if (e == start) {
                e = -1;
                break;
            }
        }
        if (e == -1) {
            /* Point inside or collinear on hull edge -> fallback */
            Py_DECREF(pts_arr);
            Py_RETURN_NONE;
        }

        int t = add_triangle(e, i, hull_next[e], -1, -1, hull_tri[e]);
        hull_tri[i] = legalize(t + 2);
        hull_tri[e] = t;

        /* Walk forward through hull */
        int next = hull_next[e];
        while (true) {
            q = hull_next[next];
            if (orient2d(x, y, coords[2 * next], coords[2 * next + 1], coords[2 * q], coords[2 * q + 1]) >= 0.0) {
                break;
            }
            t = add_triangle(next, i, q, hull_tri[i], -1, hull_tri[next]);
            hull_tri[i] = legalize(t + 2);
            hull_next[next] = next; /* mark removed */
            next = q;
        }

        /* Walk backward through hull */
        if (e == start) {
            while (true) {
                q = hull_prev[e];
                if (orient2d(x, y, coords[2 * q], coords[2 * q + 1], coords[2 * e], coords[2 * e + 1]) >= 0.0) {
                    break;
                }
                t = add_triangle(q, i, e, -1, hull_tri[e], hull_tri[q]);
                legalize(t + 2);
                hull_tri[q] = t;
                hull_next[e] = e; /* mark removed */
                e = q;
            }
        }

        hull_start = hull_prev[i] = e;
        hull_next[e] = hull_prev[next] = i;
        hull_next[i] = next;

        hull_hash[hash_key(x, y)] = i;
        hull_hash[hash_key(coords[2 * e], coords[2 * e + 1])] = e;
    }

    int n_halfedges = (int)triangles.size();
    int n_tris = n_halfedges / 3;
    if (n_tris <= 0) {
        Py_DECREF(pts_arr);
        Py_RETURN_NONE;
    }

    /* Compute Voronoi vertices = circumcenters of all n_tris triangles */
    npy_intp v_dims[2] = {n_tris, 2};
    PyObject *verts_arr = PyArray_SimpleNew(2, v_dims, NPY_DOUBLE);
    if (!verts_arr) { Py_DECREF(pts_arr); return NULL; }
    double *verts = (double *)PyArray_DATA((PyArrayObject *)verts_arr);

    for (int t = 0; t < n_tris; t++) {
        int a = triangles[3 * t];
        int b = triangles[3 * t + 1];
        int c = triangles[3 * t + 2];
        double ox, oy;
        if (!circumcenter(coords[2 * a], coords[2 * a + 1],
                          coords[2 * b], coords[2 * b + 1],
                          coords[2 * c], coords[2 * c + 1], ox, oy)) {
            Py_DECREF(verts_arr);
            Py_DECREF(pts_arr);
            Py_RETURN_NONE;
        }
        verts[2 * t] = ox;
        verts[2 * t + 1] = oy;
    }

    /* Check cocircularity (coincident circumcenters across any shared edge) and count unique ridges */
    int n_ridges = 0;
    double cocirc_tol2 = 1e-24 * scale2;
    for (int e = 0; e < n_halfedges; e++) {
        int opp = halfedges[e];
        if (opp == -1) {
            n_ridges++;
        } else if (e < opp) {
            int t1 = e / 3;
            int t2 = opp / 3;
            if (dist2(verts[2 * t1], verts[2 * t1 + 1], verts[2 * t2], verts[2 * t2 + 1]) <= cocirc_tol2) {
                /* Cocircular points -> Qhull merges facets; fallback to ScipyVoronoi */
                Py_DECREF(verts_arr);
                Py_DECREF(pts_arr);
                Py_RETURN_NONE;
            }
            n_ridges++;
        }
    }

    /* Build ridge_points and ridge_vertices arrays */
    npy_intp r_dims[2] = {n_ridges, 2};
    PyObject *rp_arr = PyArray_SimpleNew(2, r_dims, NPY_INT32);
    PyObject *rv_arr = PyArray_SimpleNew(2, r_dims, NPY_INT32);
    npy_intp pr_dims[1] = {n};
    PyObject *pr_arr = PyArray_SimpleNew(1, pr_dims, NPY_INT32);
    if (!rp_arr || !rv_arr || !pr_arr) {
        Py_XDECREF(rp_arr); Py_XDECREF(rv_arr); Py_XDECREF(pr_arr);
        Py_DECREF(verts_arr); Py_DECREF(pts_arr);
        return NULL;
    }

    int32_t *rp = (int32_t *)PyArray_DATA((PyArrayObject *)rp_arr);
    int32_t *rv = (int32_t *)PyArray_DATA((PyArrayObject *)rv_arr);
    int32_t *pr = (int32_t *)PyArray_DATA((PyArrayObject *)pr_arr);
    for (int i = 0; i < n; i++) pr[i] = i;

    int ri = 0;
    for (int e = 0; e < n_halfedges; e++) {
        int opp = halfedges[e];
        if (opp == -1 || e < opp) {
            int p = triangles[e];
            int q = triangles[(e % 3 == 2) ? e - 2 : e + 1];
            rp[2 * ri] = p;
            rp[2 * ri + 1] = q;
            rv[2 * ri] = e / 3;
            rv[2 * ri + 1] = (opp == -1) ? -1 : (opp / 3);
            ri++;
        }
    }

    /* Build per-point regions by storing one outgoing halfedge per vertex (preferring hull boundary edge) */
    std::vector<int> pt_edge(n, -1);
    std::vector<uint8_t> is_hull(n, 0);
    for (int e = 0; e < n_halfedges; e++) {
        int p = triangles[e];
        if (halfedges[e] == -1) {
            /* Incoming hull edge to next(e), outgoing hull edge from p */
            is_hull[p] = 1;
            int next_e = (e % 3 == 2) ? e - 2 : e + 1;
            is_hull[triangles[next_e]] = 1;
        }
        /* For walking CCW around p: we want an edge whose endpoint is p or start is p.
         * Let's store an edge STARTING at p; if previous edge of triangle (e_prev) has halfedge == -1,
         * prefer that e so we start at the hull boundary! */
        int prev_e = (e % 3 == 0) ? e + 2 : e - 1;
        if (pt_edge[p] == -1 || halfedges[prev_e] == -1) {
            pt_edge[p] = e;
        }
    }

    PyObject *regions_list = PyList_New(n);
    if (!regions_list) {
        Py_DECREF(rp_arr); Py_DECREF(rv_arr); Py_DECREF(pr_arr);
        Py_DECREF(verts_arr); Py_DECREF(pts_arr);
        return NULL;
    }

    std::vector<PyObject *> py_tri(n_tris);
    for (int t = 0; t < n_tris; t++) {
        py_tri[t] = PyLong_FromLong(t);
    }
    PyObject *py_neg1 = PyLong_FromLong(-1);

    std::vector<int> reg_buf;
    reg_buf.reserve(32);

    for (int p = 0; p < n; p++) {
        reg_buf.clear();
        int start_e = pt_edge[p];
        if (start_e != -1) {
            int e = start_e;
            int guard = 0;
            bool hit_hull = false;
            do {
                reg_buf.push_back(e / 3);
                int opp = halfedges[e];
                if (opp == -1) {
                    hit_hull = true;
                    break;
                }
                e = (opp % 3 == 2) ? opp - 2 : opp + 1;
                if (++guard > n_tris + 2) break;
            } while (e != start_e);
            if (hit_hull || is_hull[p]) {
                reg_buf.push_back(-1);
            }
        }
        PyObject *rlist = PyList_New((Py_ssize_t)reg_buf.size());
        for (size_t j = 0; j < reg_buf.size(); j++) {
            int v = reg_buf[j];
            PyObject *obj = (v == -1) ? py_neg1 : py_tri[v];
            Py_INCREF(obj);
            PyList_SET_ITEM(rlist, (Py_ssize_t)j, obj);
        }
        PyList_SET_ITEM(regions_list, p, rlist);
    }
    for (int t = 0; t < n_tris; t++) Py_DECREF(py_tri[t]);
    Py_DECREF(py_neg1);

    Py_DECREF(pts_arr);

    PyObject *res = PyDict_New();
    if (!res) {
        Py_DECREF(verts_arr); Py_DECREF(regions_list);
        Py_DECREF(pr_arr); Py_DECREF(rp_arr); Py_DECREF(rv_arr);
        return NULL;
    }
    PyDict_SetItemString(res, "vertices", verts_arr);
    PyDict_SetItemString(res, "regions", regions_list);
    PyDict_SetItemString(res, "point_region", pr_arr);
    PyDict_SetItemString(res, "ridge_points", rp_arr);
    PyDict_SetItemString(res, "ridge_vertices", rv_arr);
    Py_DECREF(verts_arr);
    Py_DECREF(regions_list);
    Py_DECREF(pr_arr);
    Py_DECREF(rp_arr);
    Py_DECREF(rv_arr);
    return res;
}

static PyMethodDef methods[] = {
    {"fast_voronoi", fast_voronoi, METH_VARARGS, "Fast 2D Delaunator Voronoi diagram"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_voronoi_ext",
    NULL,
    -1,
    methods
};

PyMODINIT_FUNC PyInit__voronoi_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
