#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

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

// u_pad has length N + 2 with u_pad[0] = 0.0 and u_pad[N+1] = 0.0
static inline void heat_rhs(int N, double coeff, const double* __restrict__ u_pad, double* __restrict__ du) {
    for (int i = 0; i < N; ++i) {
        du[i] = coeff * (u_pad[i + 2] - 2.0 * u_pad[i + 1] + u_pad[i]);
    }
}

static PyObject* py_solve_heat1d(PyObject* self, PyObject* arg) {
    if (!PyDict_Check(arg)) {
        PyErr_SetString(PyExc_TypeError, "problem must be a dict");
        return nullptr;
    }
    double t0 = PyFloat_AsDouble(PyDict_GetItemString(arg, "t0"));
    double t1 = PyFloat_AsDouble(PyDict_GetItemString(arg, "t1"));
    PyObject* params = PyDict_GetItemString(arg, "params");
    double alpha = PyFloat_AsDouble(PyDict_GetItemString(params, "alpha"));
    double dx = PyFloat_AsDouble(PyDict_GetItemString(params, "dx"));

    PyObject* y0_seq = PySequence_Fast(PyDict_GetItemString(arg, "y0"), "y0");
    if (!y0_seq) return nullptr;
    int N = (int)PySequence_Fast_GET_SIZE(y0_seq);

    // Aligned padded buffers: index 1..N hold state, 0 and N+1 are always 0.0
    std::vector<double> y_pad(N + 2, 0.0);
    std::vector<double> tmp_pad(N + 2, 0.0);
    std::vector<double> new_pad(N + 2, 0.0);
    PyObject** items = PySequence_Fast_ITEMS(y0_seq);
    for (int i = 0; i < N; ++i) {
        y_pad[i + 1] = PyFloat_AsDouble(items[i]);
    }
    Py_DECREF(y0_seq);
    if (PyErr_Occurred()) return nullptr;

    if (N == 0 || t1 == t0) {
        PyObject* out = PyList_New(N);
        for (int i = 0; i < N; ++i) PyList_SET_ITEM(out, i, PyFloat_FromDouble(y_pad[i + 1]));
        return out;
    }

    const double coeff = alpha / (dx * dx);
    const double rtol = 1e-6;
    const double atol = 1e-6;
    const double direction = (t1 >= t0) ? 1.0 : -1.0;

    std::vector<double> k1(N), k2(N), k3(N), k4(N), k5(N), k6(N), k7(N);

    heat_rhs(N, coeff, y_pad.data(), k1.data());

    // Initial step size (SciPy RK45)
    double d0_sq = 0.0, d1_sq = 0.0;
    for (int i = 0; i < N; ++i) {
        double yi = y_pad[i + 1];
        double sc = atol + std::abs(yi) * rtol;
        double r0 = yi / sc;
        double r1 = k1[i] / sc;
        d0_sq += r0 * r0;
        d1_sq += r1 * r1;
    }
    double d0 = std::sqrt(d0_sq / N);
    double d1 = std::sqrt(d1_sq / N);
    double h0 = (d0 < 1e-5 || d1 < 1e-5) ? 1e-6 : 0.01 * d0 / d1;
    for (int i = 0; i < N; ++i) tmp_pad[i + 1] = y_pad[i + 1] + h0 * direction * k1[i];
    heat_rhs(N, coeff, tmp_pad.data(), k2.data());
    double d2_sq = 0.0;
    for (int i = 0; i < N; ++i) {
        double sc = atol + std::abs(y_pad[i + 1]) * rtol;
        double r2 = (k2[i] - k1[i]) / sc;
        d2_sq += r2 * r2;
    }
    double d2 = std::sqrt(d2_sq / N) / h0;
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

            const double* __restrict__ y = y_pad.data() + 1;
            double* __restrict__ yt = tmp_pad.data() + 1;
            double* __restrict__ yn = new_pad.data() + 1;
            const double* __restrict__ pk1 = k1.data();
            double* __restrict__ pk2 = k2.data();
            double* __restrict__ pk3 = k3.data();
            double* __restrict__ pk4 = k4.data();
            double* __restrict__ pk5 = k5.data();
            double* __restrict__ pk6 = k6.data();
            double* __restrict__ pk7 = k7.data();

            // Stage 2
            const double h21 = h * A21;
            for (int i = 0; i < N; ++i) yt[i] = y[i] + h21 * pk1[i];
            heat_rhs(N, coeff, tmp_pad.data(), pk2);

            // Stage 3
            const double h31 = h * A31, h32 = h * A32;
            for (int i = 0; i < N; ++i) yt[i] = y[i] + h31 * pk1[i] + h32 * pk2[i];
            heat_rhs(N, coeff, tmp_pad.data(), pk3);

            // Stage 4
            const double h41 = h * A41, h42 = h * A42, h43 = h * A43;
            for (int i = 0; i < N; ++i) yt[i] = y[i] + h41 * pk1[i] + h42 * pk2[i] + h43 * pk3[i];
            heat_rhs(N, coeff, tmp_pad.data(), pk4);

            // Stage 5
            const double h51 = h * A51, h52 = h * A52, h53 = h * A53, h54 = h * A54;
            for (int i = 0; i < N; ++i) yt[i] = y[i] + h51 * pk1[i] + h52 * pk2[i] + h53 * pk3[i] + h54 * pk4[i];
            heat_rhs(N, coeff, tmp_pad.data(), pk5);

            // Stage 6
            const double h61 = h * A61, h62 = h * A62, h63 = h * A63, h64 = h * A64, h65 = h * A65;
            for (int i = 0; i < N; ++i) yt[i] = y[i] + h61 * pk1[i] + h62 * pk2[i] + h63 * pk3[i] + h64 * pk4[i] + h65 * pk5[i];
            heat_rhs(N, coeff, tmp_pad.data(), pk6);

            // New state
            const double hb1 = h * B1, hb3 = h * B3, hb4 = h * B4, hb5 = h * B5, hb6 = h * B6;
            for (int i = 0; i < N; ++i) yn[i] = y[i] + hb1 * pk1[i] + hb3 * pk3[i] + hb4 * pk4[i] + hb5 * pk5[i] + hb6 * pk6[i];

            // Stage 7 (FSAL)
            heat_rhs(N, coeff, new_pad.data(), pk7);

            // Error norm
            const double he1 = h * E1, he3 = h * E3, he4 = h * E4, he5 = h * E5, he6 = h * E6, he7 = h * E7;
            double err_sq = 0.0;
            for (int i = 0; i < N; ++i) {
                double sc = atol + std::max(std::abs(y[i]), std::abs(yn[i])) * rtol;
                double e = he1 * pk1[i] + he3 * pk3[i] + he4 * pk4[i] + he5 * pk5[i] + he6 * pk6[i] + he7 * pk7[i];
                double r = e / sc;
                err_sq += r * r;
            }
            double err_norm = std::sqrt(err_sq / N);

            if (err_norm < 1.0) {
                double factor = (err_norm == 0.0)
                    ? MAX_FACTOR
                    : std::min(MAX_FACTOR, SAFETY * std::pow(err_norm, -0.2));
                if (step_rejected) factor = std::min(1.0, factor);
                h_abs *= factor;
                t = t_new;
                y_pad.swap(new_pad);
                k1.swap(k7);
                step_accepted = true;
            } else {
                double factor = std::max(MIN_FACTOR, SAFETY * std::pow(err_norm, -0.2));
                h_abs *= factor;
                step_rejected = true;
            }
        }
    }

    PyObject* out = PyList_New(N);
    for (int i = 0; i < N; ++i) {
        PyList_SET_ITEM(out, i, PyFloat_FromDouble(y_pad[i + 1]));
    }
    return out;
}

static PyMethodDef HeatMethods[] = {
    {"solve_heat1d", py_solve_heat1d, METH_O, "Solve 1D Heat PDE with DOPRI5"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef heatmodule = {
    PyModuleDef_HEAD_INIT, "_heat1d", nullptr, -1, HeatMethods
};

} // namespace

PyMODINIT_FUNC PyInit__heat1d(void) {
    return PyModule_Create(&heatmodule);
}
