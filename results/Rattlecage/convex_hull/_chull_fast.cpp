#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

struct Pt {
    double x, y;
    int32_t idx;
};

static inline double cross(const Pt &o, const Pt &a, const Pt &b) {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

static inline double cross_xy(double ox, double oy, double ax, double ay, double bx, double by) {
    return (ax - ox) * (by - oy) - (ay - oy) * (bx - ox);
}

static std::vector<Pt> monotone_chain(std::vector<Pt> &pts) {
    size_t n = pts.size();
    if (n <= 1) return pts;
    std::sort(pts.begin(), pts.end(), [](const Pt &a, const Pt &b) {
        return (a.x < b.x) || (a.x == b.x && a.y < b.y);
    });
    std::vector<Pt> hull(2 * n);
    size_t k = 0;
    for (size_t i = 0; i < n; ++i) {
        while (k >= 2 && cross(hull[k - 2], hull[k - 1], pts[i]) <= 0.0) {
            --k;
        }
        hull[k++] = pts[i];
    }
    size_t t = k + 1;
    for (size_t i = n - 1; i > 0; --i) {
        const Pt &p = pts[i - 1];
        while (k >= t && cross(hull[k - 2], hull[k - 1], p) <= 0.0) {
            --k;
        }
        hull[k++] = p;
    }
    hull.resize(k - 1);
    return hull;
}

static PyObject *py_convex_hull(PyObject *self, PyObject *arg) {
    PyArrayObject *arr = (PyArrayObject *)PyArray_FROM_OTF(arg, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!arr) return NULL;
    if (PyArray_NDIM(arr) != 2 || PyArray_DIM(arr, 1) != 2) {
        Py_DECREF(arr);
        PyErr_SetString(PyExc_ValueError, "points must be (n, 2)");
        return NULL;
    }
    const int64_t n = PyArray_DIM(arr, 0);
    const double *data = (const double *)PyArray_DATA(arr);

    std::vector<Pt> cand;
    if (n > 64) {
        // 8-extreme Akl-Toussaint heuristic (octagon)
        int32_t i_minx = 0, i_maxx = 0, i_miny = 0, i_maxy = 0;
        int32_t i_minp = 0, i_maxp = 0, i_minm = 0, i_maxm = 0;
        double minx = data[0], maxx = data[0];
        double miny = data[1], maxy = data[1];
        double minp = data[0] + data[1], maxp = minp;
        double minm = data[0] - data[1], maxm = minm;

        for (int64_t i = 1; i < n; ++i) {
            double x = data[2 * i];
            double y = data[2 * i + 1];
            if (x < minx) { minx = x; i_minx = (int32_t)i; }
            if (x > maxx) { maxx = x; i_maxx = (int32_t)i; }
            if (y < miny) { miny = y; i_miny = (int32_t)i; }
            if (y > maxy) { maxy = y; i_maxy = (int32_t)i; }
            double p = x + y;
            if (p < minp) { minp = p; i_minp = (int32_t)i; }
            if (p > maxp) { maxp = p; i_maxp = (int32_t)i; }
            double m = x - y;
            if (m < minm) { minm = m; i_minm = (int32_t)i; }
            if (m > maxm) { maxm = m; i_maxm = (int32_t)i; }
        }

        int32_t ext_idx[8] = {i_minx, i_minp, i_miny, i_maxm, i_maxx, i_maxp, i_maxy, i_minm};
        std::vector<Pt> ext;
        ext.reserve(8);
        for (int e = 0; e < 8; ++e) {
            int32_t id = ext_idx[e];
            bool dup = false;
            for (const auto &p : ext) {
                if (p.idx == id) { dup = true; break; }
            }
            if (!dup) ext.push_back({data[2 * id], data[2 * id + 1], id});
        }
        std::vector<Pt> poly = monotone_chain(ext);
        size_t m = poly.size();

        if (m >= 3) {
            // Precompute edge equations: (dx_e)*(y - y0) - (dy_e)*(x - x0) > eps
            // <=> a_e * x + b_e * y + c_e > eps
            double a[8], b[8], c[8];
            double scale = std::max(maxx - minx, maxy - miny);
            double eps = 1e-12 * scale * scale;
            // Also compute inner axis-aligned bounding box of poly? Not needed, 8 dot tests are tiny,
            // and we can compute a conservative inner box for fast 1-check rejection!
            for (size_t e = 0; e < m; ++e) {
                const Pt &p0 = poly[e];
                const Pt &p1 = poly[(e + 1) % m];
                double dx = p1.x - p0.x;
                double dy = p1.y - p0.y;
                // cross = dx*(y - p0.y) - dy*(x - p0.x) = (-dy)*x + dx*y + (dy*p0.x - dx*p0.y)
                a[e] = -dy;
                b[e] = dx;
                c[e] = dy * p0.x - dx * p0.y - eps;
            }

            cand.reserve(1024);
            if (m == 8) {
                for (int64_t i = 0; i < n; ++i) {
                    double x = data[2 * i];
                    double y = data[2 * i + 1];
                    if (a[0]*x + b[0]*y + c[0] > 0.0 &&
                        a[1]*x + b[1]*y + c[1] > 0.0 &&
                        a[2]*x + b[2]*y + c[2] > 0.0 &&
                        a[3]*x + b[3]*y + c[3] > 0.0 &&
                        a[4]*x + b[4]*y + c[4] > 0.0 &&
                        a[5]*x + b[5]*y + c[5] > 0.0 &&
                        a[6]*x + b[6]*y + c[6] > 0.0 &&
                        a[7]*x + b[7]*y + c[7] > 0.0) {
                        continue;
                    }
                    cand.push_back({x, y, (int32_t)i});
                }
            } else {
                for (int64_t i = 0; i < n; ++i) {
                    double x = data[2 * i];
                    double y = data[2 * i + 1];
                    bool inside = true;
                    for (size_t e = 0; e < m; ++e) {
                        if (a[e]*x + b[e]*y + c[e] <= 0.0) {
                            inside = false;
                            break;
                        }
                    }
                    if (!inside) cand.push_back({x, y, (int32_t)i});
                }
            }
        } else {
            cand.resize((size_t)n);
            for (int64_t i = 0; i < n; ++i) {
                cand[(size_t)i] = {data[2 * i], data[2 * i + 1], (int32_t)i};
            }
        }
    } else {
        cand.resize((size_t)n);
        for (int64_t i = 0; i < n; ++i) {
            cand[(size_t)i] = {data[2 * i], data[2 * i + 1], (int32_t)i};
        }
    }

    std::vector<Pt> hull = monotone_chain(cand);
    Py_DECREF(arr);

    Py_ssize_t h = (Py_ssize_t)hull.size();
    PyObject *verts = PyList_New(h);
    PyObject *hpts = PyList_New(h);
    if (!verts || !hpts) {
        Py_XDECREF(verts);
        Py_XDECREF(hpts);
        return NULL;
    }
    for (Py_ssize_t i = 0; i < h; ++i) {
        PyList_SET_ITEM(verts, i, PyLong_FromLong(hull[(size_t)i].idx));
        PyObject *pair = PyList_New(2);
        PyList_SET_ITEM(pair, 0, PyFloat_FromDouble(hull[(size_t)i].x));
        PyList_SET_ITEM(pair, 1, PyFloat_FromDouble(hull[(size_t)i].y));
        PyList_SET_ITEM(hpts, i, pair);
    }
    PyObject *res = PyDict_New();
    PyDict_SetItemString(res, "hull_vertices", verts);
    PyDict_SetItemString(res, "hull_points", hpts);
    Py_DECREF(verts);
    Py_DECREF(hpts);
    return res;
}

static PyMethodDef methods[] = {
    {"convex_hull", py_convex_hull, METH_O, "Fast 2D convex hull"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_chull_fast",
    NULL,
    -1,
    methods
};

PyMODINIT_FUNC PyInit__chull_fast(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
