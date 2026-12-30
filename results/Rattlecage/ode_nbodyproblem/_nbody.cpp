#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

// Dormand-Prince RK45 coefficients (identical to SciPy RK45)
static constexpr double A21 = 1.0 / 5.0;
static constexpr double A31 = 3.0 / 40.0, A32 = 9.0 / 40.0;
static constexpr double A41 = 44.0 / 45.0, A42 = -56.0 / 15.0, A43 = 32.0 / 9.0;
static constexpr double A51 = 19372.0 / 6561.0, A52 = -25360.0 / 2187.0, A53 = 64448.0 / 6561.0, A54 = -212.0 / 729.0;
static constexpr double A61 = 9017.0 / 3168.0, A62 = -355.0 / 33.0, A63 = 46732.0 / 5247.0, A64 = 49.0 / 176.0, A65 = -5103.0 / 18656.0;

static constexpr double B1 = 35.0 / 384.0;
static constexpr double B3 = 500.0 / 1113.0;
static constexpr double B4 = 125.0 / 192.0;
static constexpr double B5 = -2187.0 / 6784.0;
static constexpr double B6 = 11.0 / 84.0;

static constexpr double E1 = -71.0 / 57600.0;
static constexpr double E3 = 71.0 / 16695.0;
static constexpr double E4 = -71.0 / 1920.0;
static constexpr double E5 = 17253.0 / 339200.0;
static constexpr double E6 = -22.0 / 525.0;
static constexpr double E7 = 1.0 / 40.0;

static inline void nbody_rhs(
    int N,
    const double* __restrict__ masses,
    double eps2,
    const double* __restrict__ y,
    double* __restrict__ dy
) {
    // State layout: SoA or AoS? Keep SoA internally for vectorization:
    // px[0..N-1], py[N..2N-1], pz[2N..3N-1], vx[3N..4N-1], vy[4N..5N-1], vz[5N..6N-1]
    const double* __restrict__ px = y;
    const double* __restrict__ py = y + N;
    const double* __restrict__ pz = y + 2 * N;
    const double* __restrict__ vx = y + 3 * N;
    const double* __restrict__ vy = y + 4 * N;
    const double* __restrict__ vz = y + 5 * N;

    double* __restrict__ dpx = dy;
    double* __restrict__ dpy = dy + N;
    double* __restrict__ dpz = dy + 2 * N;
    double* __restrict__ ax = dy + 3 * N;
    double* __restrict__ ay = dy + 4 * N;
    double* __restrict__ az = dy + 5 * N;

    for (int i = 0; i < N; ++i) {
        dpx[i] = vx[i];
        dpy[i] = vy[i];
        dpz[i] = vz[i];
        ax[i] = 0.0;
        ay[i] = 0.0;
        az[i] = 0.0;
    }

    for (int i = 0; i < N; ++i) {
        double xi = px[i], yi = py[i], zi = pz[i];
        double mi = masses[i];
        double axi = ax[i], ayi = ay[i], azi = az[i];
        for (int j = i + 1; j < N; ++j) {
            double dx = px[j] - xi;
            double dy_ = py[j] - yi;
            double dz = pz[j] - zi;
            double r2 = dx * dx + dy_ * dy_ + dz * dz + eps2;
            double inv_r = 1.0 / std::sqrt(r2);
            double inv_r3 = inv_r * inv_r * inv_r;
            double fi = masses[j] * inv_r3;
            double fj = mi * inv_r3;
            axi += fi * dx;
            ayi += fi * dy_;
            azi += fi * dz;
            ax[j] -= fj * dx;
            ay[j] -= fj * dy_;
            az[j] -= fj * dz;
        }
        ax[i] = axi;
        ay[i] = ayi;
        az[i] = azi;
    }
}

static inline double rms_norm(int n, const double* x) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += x[i] * x[i];
    return std::sqrt(s / n);
}

static PyObject* py_solve_nbody(PyObject* self, PyObject* arg) {
    if (!PyDict_Check(arg)) {
        PyErr_SetString(PyExc_TypeError, "problem must be a dict");
        return nullptr;
    }
    double t0 = PyFloat_AsDouble(PyDict_GetItemString(arg, "t0"));
    double t1 = PyFloat_AsDouble(PyDict_GetItemString(arg, "t1"));
    double softening = PyFloat_AsDouble(PyDict_GetItemString(arg, "softening"));
    int N = (int)PyLong_AsLong(PyDict_GetItemString(arg, "num_bodies"));

    PyObject* y0_seq = PySequence_Fast(PyDict_GetItemString(arg, "y0"), "y0");
    PyObject* m_seq = PySequence_Fast(PyDict_GetItemString(arg, "masses"), "masses");
    if (!y0_seq || !m_seq) {
        Py_XDECREF(y0_seq);
        Py_XDECREF(m_seq);
        return nullptr;
    }

    const int dim = 6 * N;
    std::vector<double> masses(N);
    PyObject** m_items = PySequence_Fast_ITEMS(m_seq);
    for (int i = 0; i < N; ++i) masses[i] = PyFloat_AsDouble(m_items[i]);

    // Convert AoS [x0,y0,z0, ..., vx0,vy0,vz0, ...] to SoA [px..., py..., pz..., vx..., vy..., vz...]
    std::vector<double> y(dim);
    PyObject** y_items = PySequence_Fast_ITEMS(y0_seq);
    for (int i = 0; i < N; ++i) {
        y[i]         = PyFloat_AsDouble(y_items[3 * i]);
        y[N + i]     = PyFloat_AsDouble(y_items[3 * i + 1]);
        y[2 * N + i] = PyFloat_AsDouble(y_items[3 * i + 2]);
        y[3 * N + i] = PyFloat_AsDouble(y_items[3 * N + 3 * i]);
        y[4 * N + i] = PyFloat_AsDouble(y_items[3 * N + 3 * i + 1]);
        y[5 * N + i] = PyFloat_AsDouble(y_items[3 * N + 3 * i + 2]);
    }
    Py_DECREF(y0_seq);
    Py_DECREF(m_seq);
    if (PyErr_Occurred()) return nullptr;

    if (t1 == t0) {
        PyObject* out = PyList_New(dim);
        for (int i = 0; i < N; ++i) {
            PyList_SET_ITEM(out, 3 * i, PyFloat_FromDouble(y[i]));
            PyList_SET_ITEM(out, 3 * i + 1, PyFloat_FromDouble(y[N + i]));
            PyList_SET_ITEM(out, 3 * i + 2, PyFloat_FromDouble(y[2 * N + i]));
            PyList_SET_ITEM(out, 3 * N + 3 * i, PyFloat_FromDouble(y[3 * N + i]));
            PyList_SET_ITEM(out, 3 * N + 3 * i + 1, PyFloat_FromDouble(y[4 * N + i]));
            PyList_SET_ITEM(out, 3 * N + 3 * i + 2, PyFloat_FromDouble(y[5 * N + i]));
        }
        return out;
    }

    const double eps2 = softening * softening;
    const double rtol = 1e-8;
    const double atol = 1e-8;
    const double direction = (t1 >= t0) ? 1.0 : -1.0;

    std::vector<double> k1(dim), k2(dim), k3(dim), k4(dim), k5(dim), k6(dim), k7(dim);
    std::vector<double> y_tmp(dim), y_new(dim);

    nbody_rhs(N, masses.data(), eps2, y.data(), k1.data());

    // Initial step size selection (Hairer / SciPy)
    double d0_sq = 0.0, d1_sq = 0.0;
    for (int i = 0; i < dim; ++i) {
        double sc = atol + std::abs(y[i]) * rtol;
        double r0 = y[i] / sc;
        double r1 = k1[i] / sc;
        d0_sq += r0 * r0;
        d1_sq += r1 * r1;
    }
    double d0 = std::sqrt(d0_sq / dim);
    double d1 = std::sqrt(d1_sq / dim);
    double h0 = (d0 < 1e-5 || d1 < 1e-5) ? 1e-6 : 0.01 * d0 / d1;
    for (int i = 0; i < dim; ++i) y_tmp[i] = y[i] + h0 * direction * k1[i];
    nbody_rhs(N, masses.data(), eps2, y_tmp.data(), k2.data());
    double d2_sq = 0.0;
    for (int i = 0; i < dim; ++i) {
        double sc = atol + std::abs(y[i]) * rtol;
        double r2 = (k2[i] - k1[i]) / sc;
        d2_sq += r2 * r2;
    }
    double d2 = std::sqrt(d2_sq / dim) / h0;
    double h1 = (d1 <= 1e-15 && d2 <= 1e-15)
        ? std::max(1e-6, h0 * 1e-3)
        : std::pow(0.01 / std::max(d1, d2), 1.0 / 5.0);
    double h_abs = std::min(100.0 * h0, h1);

    double t = t0;
    constexpr double SAFETY = 0.9;
    constexpr double MIN_FACTOR = 0.2;
    constexpr double MAX_FACTOR = 10.0;

    while (direction * (t1 - t) > 0.0) {
        double rem = std::abs(t1 - t);
        if (h_abs > rem) h_abs = rem;
        double min_step = 10.0 * std::abs(std::nextafter(t, direction * INFINITY) - t);
        if (h_abs < min_step) h_abs = min_step;

        bool step_accepted = false;
        bool step_rejected = false;

        while (!step_accepted) {
            double h = h_abs * direction;
            double t_new = t + h;
            if (direction * (t_new - t1) > 0.0) {
                t_new = t1;
                h = t_new - t;
                h_abs = std::abs(h);
            }

            // Stage 2
            for (int i = 0; i < dim; ++i)
                y_tmp[i] = y[i] + h * (A21 * k1[i]);
            nbody_rhs(N, masses.data(), eps2, y_tmp.data(), k2.data());

            // Stage 3
            for (int i = 0; i < dim; ++i)
                y_tmp[i] = y[i] + h * (A31 * k1[i] + A32 * k2[i]);
            nbody_rhs(N, masses.data(), eps2, y_tmp.data(), k3.data());

            // Stage 4
            for (int i = 0; i < dim; ++i)
                y_tmp[i] = y[i] + h * (A41 * k1[i] + A42 * k2[i] + A43 * k3[i]);
            nbody_rhs(N, masses.data(), eps2, y_tmp.data(), k4.data());

            // Stage 5
            for (int i = 0; i < dim; ++i)
                y_tmp[i] = y[i] + h * (A51 * k1[i] + A52 * k2[i] + A53 * k3[i] + A54 * k4[i]);
            nbody_rhs(N, masses.data(), eps2, y_tmp.data(), k5.data());

            // Stage 6
            for (int i = 0; i < dim; ++i)
                y_tmp[i] = y[i] + h * (A61 * k1[i] + A62 * k2[i] + A63 * k3[i] + A64 * k4[i] + A65 * k5[i]);
            nbody_rhs(N, masses.data(), eps2, y_tmp.data(), k6.data());

            // New state (5th order)
            for (int i = 0; i < dim; ++i)
                y_new[i] = y[i] + h * (B1 * k1[i] + B3 * k3[i] + B4 * k4[i] + B5 * k5[i] + B6 * k6[i]);

            // Stage 7 (FSAL)
            nbody_rhs(N, masses.data(), eps2, y_new.data(), k7.data());

            // Error norm
            double err_sq = 0.0;
            for (int i = 0; i < dim; ++i) {
                double sc = atol + std::max(std::abs(y[i]), std::abs(y_new[i])) * rtol;
                double e = h * (E1 * k1[i] + E3 * k3[i] + E4 * k4[i] + E5 * k5[i] + E6 * k6[i] + E7 * k7[i]);
                double r = e / sc;
                err_sq += r * r;
            }
            double err_norm = std::sqrt(err_sq / dim);

            if (err_norm < 1.0) {
                double factor;
                if (err_norm == 0.0) {
                    factor = MAX_FACTOR;
                } else {
                    factor = std::min(MAX_FACTOR, SAFETY * std::pow(err_norm, -0.2));
                }
                if (step_rejected) factor = std::min(1.0, factor);
                h_abs *= factor;
                t = t_new;
                y.swap(y_new);
                k1.swap(k7);
                step_accepted = true;
            } else {
                double factor = std::max(MIN_FACTOR, SAFETY * std::pow(err_norm, -0.2));
                h_abs *= factor;
                step_rejected = true;
            }
        }
    }

    // Convert SoA back to AoS Python list
    PyObject* out = PyList_New(dim);
    for (int i = 0; i < N; ++i) {
        PyList_SET_ITEM(out, 3 * i, PyFloat_FromDouble(y[i]));
        PyList_SET_ITEM(out, 3 * i + 1, PyFloat_FromDouble(y[N + i]));
        PyList_SET_ITEM(out, 3 * i + 2, PyFloat_FromDouble(y[2 * N + i]));
        PyList_SET_ITEM(out, 3 * N + 3 * i, PyFloat_FromDouble(y[3 * N + i]));
        PyList_SET_ITEM(out, 3 * N + 3 * i + 1, PyFloat_FromDouble(y[4 * N + i]));
        PyList_SET_ITEM(out, 3 * N + 3 * i + 2, PyFloat_FromDouble(y[5 * N + i]));
    }
    return out;
}

static PyMethodDef NBodyMethods[] = {
    {"solve_nbody", py_solve_nbody, METH_O, "Solve N-body ODE with DOPRI5"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef nbodymodule = {
    PyModuleDef_HEAD_INIT, "_nbody", nullptr, -1, NBodyMethods
};

} // namespace

PyMODINIT_FUNC PyInit__nbody(void) {
    return PyModule_Create(&nbodymodule);
}
