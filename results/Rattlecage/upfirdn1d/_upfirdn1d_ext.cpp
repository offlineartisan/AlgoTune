#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cstdint>

static inline long long my_gcd(long long a, long long b) {
    while (b != 0) {
        long long t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static PyObject* run_upfirdn_one(const double* __restrict__ h_orig, Py_ssize_t lh_orig,
                                 const double* __restrict__ x, Py_ssize_t lx,
                                 long long up_orig, long long down_orig) {
    if (lx <= 0 || lh_orig <= 0) {
        npy_intp dim[1] = {0};
        return PyArray_SimpleNew(1, dim, NPY_DOUBLE);
    }

    long long g = my_gcd(up_orig, down_orig);
    long long u = up_orig / g;
    long long d = down_orig / g;

    Py_ssize_t lh = (lh_orig - 1) / g + 1;
    std::vector<double> h_vec(lh);
    for (Py_ssize_t r = 0; r < lh; ++r) h_vec[r] = h_orig[r * g];
    const double* __restrict__ h = h_vec.data();

    Py_ssize_t out_len = ((lx - 1) * u + lh - 1) / d + 1;
    npy_intp dim[1] = {out_len};
    PyArrayObject* out_arr = (PyArrayObject*)PyArray_SimpleNew(1, dim, NPY_DOUBLE);
    if (!out_arr) return NULL;
    double* __restrict__ y = (double*)PyArray_DATA(out_arr);

    // Special case 1: lh == 1 (e.g. up == 8, down == 8)
    if (lh == 1) {
        double h0 = h[0];
        if (u == 1 && d == 1) {
            for (Py_ssize_t k = 0; k < out_len; ++k) y[k] = h0 * x[k];
            return (PyObject*)out_arr;
        }
        if (u == 1) {
            for (Py_ssize_t k = 0; k < out_len; ++k) {
                Py_ssize_t idx = k * d;
                y[k] = (idx < lx) ? (h0 * x[idx]) : 0.0;
            }
            return (PyObject*)out_arr;
        }
    }

    // Special case 2: u == 1 (FIR + downsample by d)
    if (u == 1) {
        // y[k] = sum_{r=0}^{lh-1} h[r] * x[k*d - r]
        // Interior: k*d >= lh - 1 and k*d < lx
        Py_ssize_t k_start = (lh - 1 + d - 1) / d;
        Py_ssize_t k_end = (lx + d - 1) / d; // first k with k*d >= lx
        if (k_start > out_len) k_start = out_len;
        if (k_end > out_len) k_end = out_len;
        if (k_end < k_start) k_end = k_start;

        // Left boundary
        for (Py_ssize_t k = 0; k < k_start; ++k) {
            Py_ssize_t pos = k * d;
            double acc = 0.0;
            Py_ssize_t r_max = std::min(lh - 1, pos);
            Py_ssize_t r_min = std::max<Py_ssize_t>(0, pos - (lx - 1));
            for (Py_ssize_t r = r_min; r <= r_max; ++r) {
                acc += h[r] * x[pos - r];
            }
            y[k] = acc;
        }

        // Interior (zero bounds checks!)
        if (d == 1) {
            if (lh == 8) {
                const double h0 = h[0], h1 = h[1], h2 = h[2], h3 = h[3];
                const double h4 = h[4], h5 = h[5], h6 = h[6], h7 = h[7];
                #pragma GCC ivdep
                for (Py_ssize_t k = k_start; k < k_end; ++k) {
                    y[k] = h0 * x[k]     + h1 * x[k - 1] + h2 * x[k - 2] + h3 * x[k - 3]
                         + h4 * x[k - 4] + h5 * x[k - 5] + h6 * x[k - 6] + h7 * x[k - 7];
                }
            } else if (lh == 4) {
                const double h0 = h[0], h1 = h[1], h2 = h[2], h3 = h[3];
                #pragma GCC ivdep
                for (Py_ssize_t k = k_start; k < k_end; ++k) {
                    y[k] = h0 * x[k] + h1 * x[k - 1] + h2 * x[k - 2] + h3 * x[k - 3];
                }
            } else if (lh == 2) {
                const double h0 = h[0], h1 = h[1];
                #pragma GCC ivdep
                for (Py_ssize_t k = k_start; k < k_end; ++k) {
                    y[k] = h0 * x[k] + h1 * x[k - 1];
                }
            } else {
                for (Py_ssize_t k = k_start; k < k_end; ++k) {
                    double acc = 0.0;
                    for (Py_ssize_t r = 0; r < lh; ++r) acc += h[r] * x[k - r];
                    y[k] = acc;
                }
            }
        } else if (lh == 8) {
            const double h0 = h[0], h1 = h[1], h2 = h[2], h3 = h[3];
            const double h4 = h[4], h5 = h[5], h6 = h[6], h7 = h[7];
            for (Py_ssize_t k = k_start; k < k_end; ++k) {
                const double* xp = x + k * d;
                y[k] = h0 * xp[0]  + h1 * xp[-1] + h2 * xp[-2] + h3 * xp[-3]
                     + h4 * xp[-4] + h5 * xp[-5] + h6 * xp[-6] + h7 * xp[-7];
            }
        } else if (lh == 4) {
            const double h0 = h[0], h1 = h[1], h2 = h[2], h3 = h[3];
            for (Py_ssize_t k = k_start; k < k_end; ++k) {
                const double* xp = x + k * d;
                y[k] = h0 * xp[0] + h1 * xp[-1] + h2 * xp[-2] + h3 * xp[-3];
            }
        } else if (lh == 2) {
            const double h0 = h[0], h1 = h[1];
            for (Py_ssize_t k = k_start; k < k_end; ++k) {
                const double* xp = x + k * d;
                y[k] = h0 * xp[0] + h1 * xp[-1];
            }
        } else {
            for (Py_ssize_t k = k_start; k < k_end; ++k) {
                const double* xp = x + k * d;
                double acc = 0.0;
                for (Py_ssize_t r = 0; r < lh; ++r) acc += h[r] * xp[-r];
                y[k] = acc;
            }
        }

        // Right boundary
        for (Py_ssize_t k = k_end; k < out_len; ++k) {
            Py_ssize_t pos = k * d;
            double acc = 0.0;
            Py_ssize_t r_max = std::min(lh - 1, pos);
            Py_ssize_t r_min = std::max<Py_ssize_t>(0, pos - (lx - 1));
            for (Py_ssize_t r = r_min; r <= r_max; ++r) {
                acc += h[r] * x[pos - r];
            }
            y[k] = acc;
        }
        return (PyObject*)out_arr;
    }

    // Special case 3: d == 1 (upsample by u + FIR)
    if (d == 1) {
        // y[m*u + p] = sum_{t >= 0, p + t*u < lh} h[p + t*u] * x[m - t]
        if (u == 8 && lh == 8) {
            const double h0 = h[0], h1 = h[1], h2 = h[2], h3 = h[3];
            const double h4 = h[4], h5 = h[5], h6 = h[6], h7 = h[7];
            for (Py_ssize_t m = 0; m < lx; ++m) {
                double xm = x[m];
                double* yp = y + m * 8;
                yp[0] = h0 * xm; yp[1] = h1 * xm; yp[2] = h2 * xm; yp[3] = h3 * xm;
                yp[4] = h4 * xm; yp[5] = h5 * xm; yp[6] = h6 * xm; yp[7] = h7 * xm;
            }
            return (PyObject*)out_arr;
        }
        if (u == 4 && lh == 8) {
            const double h0 = h[0], h1 = h[1], h2 = h[2], h3 = h[3];
            const double h4 = h[4], h5 = h[5], h6 = h[6], h7 = h[7];
            // m = 0
            {
                double x0 = x[0];
                y[0] = h0 * x0; y[1] = h1 * x0; y[2] = h2 * x0; y[3] = h3 * x0;
            }
            for (Py_ssize_t m = 1; m < lx; ++m) {
                double xm = x[m], xm1 = x[m - 1];
                double* yp = y + m * 4;
                yp[0] = h0 * xm + h4 * xm1;
                yp[1] = h1 * xm + h5 * xm1;
                yp[2] = h2 * xm + h6 * xm1;
                yp[3] = h3 * xm + h7 * xm1;
            }
            // Tail m = lx (outputs 4*lx .. 4*lx + 3)
            {
                double xl = x[lx - 1];
                double* yp = y + lx * 4;
                yp[0] = h4 * xl; yp[1] = h5 * xl; yp[2] = h6 * xl; yp[3] = h7 * xl;
            }
            return (PyObject*)out_arr;
        }
        if (u == 4 && lh == 4) {
            const double h0 = h[0], h1 = h[1], h2 = h[2], h3 = h[3];
            for (Py_ssize_t m = 0; m < lx; ++m) {
                double xm = x[m];
                double* yp = y + m * 4;
                yp[0] = h0 * xm; yp[1] = h1 * xm; yp[2] = h2 * xm; yp[3] = h3 * xm;
            }
            return (PyObject*)out_arr;
        }
        if (u == 2 && lh == 8) {
            const double h0 = h[0], h1 = h[1], h2 = h[2], h3 = h[3];
            const double h4 = h[4], h5 = h[5], h6 = h[6], h7 = h[7];
            Py_ssize_t m_start = std::min<Py_ssize_t>(3, lx);
            for (Py_ssize_t m = 0; m < m_start; ++m) {
                double a0 = h0 * x[m], a1 = h1 * x[m];
                if (m >= 1) { a0 += h2 * x[m - 1]; a1 += h3 * x[m - 1]; }
                if (m >= 2) { a0 += h4 * x[m - 2]; a1 += h5 * x[m - 2]; }
                y[2 * m] = a0;
                y[2 * m + 1] = a1;
            }
            for (Py_ssize_t m = m_start; m < lx; ++m) {
                double x0 = x[m], x1 = x[m - 1], x2 = x[m - 2], x3 = x[m - 3];
                y[2 * m]     = h0 * x0 + h2 * x1 + h4 * x2 + h6 * x3;
                y[2 * m + 1] = h1 * x0 + h3 * x1 + h5 * x2 + h7 * x3;
            }
            for (Py_ssize_t k = 2 * lx; k < out_len; ++k) {
                double acc = 0.0;
                Py_ssize_t p = k & 1;
                Py_ssize_t m0 = k >> 1;
                for (Py_ssize_t t = 0; p + 2 * t < 8; ++t) {
                    Py_ssize_t xi = m0 - t;
                    if (xi >= 0 && xi < lx) acc += h[p + 2 * t] * x[xi];
                }
                y[k] = acc;
            }
            return (PyObject*)out_arr;
        }
        if (u == 2 && lh == 4) {
            const double h0 = h[0], h1 = h[1], h2 = h[2], h3 = h[3];
            y[0] = h0 * x[0];
            y[1] = h1 * x[0];
            for (Py_ssize_t m = 1; m < lx; ++m) {
                double x0 = x[m], x1 = x[m - 1];
                y[2 * m]     = h0 * x0 + h2 * x1;
                y[2 * m + 1] = h1 * x0 + h3 * x1;
            }
            y[2 * lx]     = h2 * x[lx - 1];
            y[2 * lx + 1] = h3 * x[lx - 1];
            return (PyObject*)out_arr;
        }
        if (u == 2 && lh == 2) {
            const double h0 = h[0], h1 = h[1];
            for (Py_ssize_t m = 0; m < lx; ++m) {
                double xm = x[m];
                y[2 * m] = h0 * xm;
                y[2 * m + 1] = h1 * xm;
            }
            return (PyObject*)out_arr;
        }
    }

    // General polyphase fallback for any (u, d, lh)
    for (Py_ssize_t k = 0; k < out_len; ++k) {
        long long pos = k * d;
        long long p = pos % u;
        long long m_start = pos / u;
        double acc = 0.0;
        for (long long r = p, m = m_start; r < lh && m >= 0; r += u, --m) {
            if (m < lx) acc += h[r] * x[m];
        }
        y[k] = acc;
    }
    return (PyObject*)out_arr;
}

static PyObject* solve_batch(PyObject* self, PyObject* args) {
    PyObject* prob_obj;
    if (!PyArg_ParseTuple(args, "O", &prob_obj)) return NULL;
    PyObject* seq = PySequence_Fast(prob_obj, "problem must be a list");
    if (!seq) return NULL;
    Py_ssize_t nprob = PySequence_Fast_GET_SIZE(seq);
    PyObject** items = PySequence_Fast_ITEMS(seq);

    PyObject* res_list = PyList_New(nprob);
    if (!res_list) { Py_DECREF(seq); return NULL; }

    for (Py_ssize_t i = 0; i < nprob; ++i) {
        PyObject* tup = PySequence_Fast(items[i], "item must be tuple");
        if (!tup || PySequence_Fast_GET_SIZE(tup) != 4) {
            Py_XDECREF(tup); Py_DECREF(res_list); Py_DECREF(seq);
            PyErr_SetString(PyExc_ValueError, "expected 4-tuple (h, x, up, down)");
            return NULL;
        }
        PyObject** t = PySequence_Fast_ITEMS(tup);
        PyArrayObject* h_arr = (PyArrayObject*)PyArray_FROM_OTF(t[0], NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
        PyArrayObject* x_arr = (PyArrayObject*)PyArray_FROM_OTF(t[1], NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
        long long up = PyLong_AsLongLong(t[2]);
        long long down = PyLong_AsLongLong(t[3]);
        Py_DECREF(tup);
        if (!h_arr || !x_arr || PyErr_Occurred()) {
            Py_XDECREF(h_arr); Py_XDECREF(x_arr); Py_DECREF(res_list); Py_DECREF(seq);
            return NULL;
        }

        PyObject* out = run_upfirdn_one(
            (const double*)PyArray_DATA(h_arr), PyArray_SIZE(h_arr),
            (const double*)PyArray_DATA(x_arr), PyArray_SIZE(x_arr),
            up, down
        );
        Py_DECREF(h_arr);
        Py_DECREF(x_arr);
        if (!out) {
            Py_DECREF(res_list); Py_DECREF(seq);
            return NULL;
        }
        PyList_SET_ITEM(res_list, i, out);
    }

    Py_DECREF(seq);
    return res_list;
}

static PyMethodDef Methods[] = {
    {"solve_batch", solve_batch, METH_VARARGS, "Fast AVX-512 polyphase upfirdn1d."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_upfirdn1d_ext",
    NULL,
    -1,
    Methods
};

PyMODINIT_FUNC PyInit__upfirdn1d_ext(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
