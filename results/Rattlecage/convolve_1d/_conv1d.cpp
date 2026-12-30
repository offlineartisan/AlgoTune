#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <fftw3.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

namespace {

static std::vector<size_t> candidate_fftw_lens(size_t target) {
    std::vector<size_t> cands;
    if (target <= 32) { cands.push_back(32); return cands; }
    size_t limit = target + target / 25 + 64;
    for (size_t p7 = 1; p7 <= 49; p7 *= 7) {
        for (size_t p5 = p7; p5 <= limit; p5 *= 5) {
            for (size_t p3 = p5; p3 <= limit; p3 *= 3) {
                size_t val = p3 << 5;
                while (val < target) val <<= 1;
                if (val <= limit) cands.push_back(val);
            }
        }
    }
    std::sort(cands.begin(), cands.end());
    cands.erase(std::unique(cands.begin(), cands.end()), cands.end());
    if (cands.empty()) {
        size_t p2 = 32;
        while (p2 < target) p2 <<= 1;
        cands.push_back(p2);
    }
    if (cands.size() > 8) {
        std::vector<size_t> picked;
        picked.reserve(8);
        picked.push_back(cands[0]);
        for (size_t c : cands) {
            if (picked.size() >= 8) break;
            if ((c & 255) == 0 && c != picked[0]) picked.push_back(c);
        }
        for (size_t c : cands) {
            if (picked.size() >= 8) break;
            if (std::find(picked.begin(), picked.end(), c) == picked.end()) picked.push_back(c);
        }
        return picked;
    }
    return cands;
}

struct PlanF32 {
    size_t N = 0;
    float* buf_a = nullptr;
    float* buf_b = nullptr;
    fftwf_complex* spec_a = nullptr;
    fftwf_complex* spec_b = nullptr;
    fftwf_plan p_fwd = nullptr;
    fftwf_plan p_inv = nullptr;

    void init(size_t n) {
        N = n;
        buf_a = fftwf_alloc_real(N);
        buf_b = fftwf_alloc_real(N);
        spec_a = fftwf_alloc_complex(N / 2 + 1);
        spec_b = fftwf_alloc_complex(N / 2 + 1);
        p_fwd = fftwf_plan_dft_r2c_1d((int)N, buf_a, spec_a, FFTW_ESTIMATE);
        p_inv = fftwf_plan_dft_c2r_1d((int)N, spec_a, buf_a, FFTW_ESTIMATE);
    }
    ~PlanF32() {
        if (p_fwd) fftwf_destroy_plan(p_fwd);
        if (p_inv) fftwf_destroy_plan(p_inv);
        if (buf_a) fftwf_free(buf_a);
        if (buf_b) fftwf_free(buf_b);
        if (spec_a) fftwf_free(spec_a);
        if (spec_b) fftwf_free(spec_b);
    }
};

struct PlanF64 {
    size_t N = 0;
    double* buf_a = nullptr;
    double* buf_b = nullptr;
    fftw_complex* spec_a = nullptr;
    fftw_complex* spec_b = nullptr;
    fftw_plan p_fwd = nullptr;
    fftw_plan p_inv = nullptr;

    void init(size_t n) {
        N = n;
        buf_a = fftw_alloc_real(N);
        buf_b = fftw_alloc_real(N);
        spec_a = fftw_alloc_complex(N / 2 + 1);
        spec_b = fftw_alloc_complex(N / 2 + 1);
        p_fwd = fftw_plan_dft_r2c_1d((int)N, buf_a, spec_a, FFTW_ESTIMATE);
        p_inv = fftw_plan_dft_c2r_1d((int)N, spec_a, buf_a, FFTW_ESTIMATE);
    }
    ~PlanF64() {
        if (p_fwd) fftw_destroy_plan(p_fwd);
        if (p_inv) fftw_destroy_plan(p_inv);
        if (buf_a) fftw_free(buf_a);
        if (buf_b) fftw_free(buf_b);
        if (spec_a) fftw_free(spec_a);
        if (spec_b) fftw_free(spec_b);
    }
};

static std::unordered_map<size_t, PlanF32> g_plans32;
static std::unordered_map<size_t, PlanF64> g_plans64;

static size_t pick_fastest_n32(size_t out_n) {
    auto cands = candidate_fftw_lens(out_n);
    if (cands.size() == 1 || out_n < 65536) return cands[0];

    size_t best_N = cands[0];
    double best_ns = 1e30;
    for (size_t N : cands) {
        float* a = fftwf_alloc_real(N);
        fftwf_complex* A = fftwf_alloc_complex(N / 2 + 1);
        fftwf_plan pf = fftwf_plan_dft_r2c_1d((int)N, a, A, FFTW_ESTIMATE);
        fftwf_plan pi = fftwf_plan_dft_c2r_1d((int)N, A, a, FFTW_ESTIMATE);
        std::memset(a, 0, N * sizeof(float));
        fftwf_execute_dft_r2c(pf, a, A);
        auto t0 = std::chrono::steady_clock::now();
        fftwf_execute_dft_r2c(pf, a, A);
        fftwf_execute_dft_c2r(pi, A, a);
        double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
        fftwf_destroy_plan(pf);
        fftwf_destroy_plan(pi);
        fftwf_free(a);
        fftwf_free(A);
        if (ns < best_ns) { best_ns = ns; best_N = N; }
    }
    return best_N;
}

static void direct_convolve_f64(const double* __restrict__ a, size_t na, const double* __restrict__ b, size_t nb, double* __restrict__ out) {
    if (na < nb) { std::swap(a, b); std::swap(na, nb); }
    size_t out_n = na + nb - 1;
    std::memset(out, 0, out_n * sizeof(double));
    for (size_t j = 0; j < nb; ++j) {
        double bj = b[j];
        double* __restrict__ dst = out + j;
        for (size_t i = 0; i < na; ++i) dst[i] += a[i] * bj;
    }
}

static PyObject* py_convolve1d(PyObject* self, PyObject* args) {
    PyObject *oa, *ob;
    if (!PyArg_ParseTuple(args, "OO", &oa, &ob)) return nullptr;

    PyArrayObject* aa = (PyArrayObject*)PyArray_FROM_OTF(oa, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    PyArrayObject* ab = (PyArrayObject*)PyArray_FROM_OTF(ob, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS);
    if (!aa || !ab) {
        Py_XDECREF(aa); Py_XDECREF(ab);
        return nullptr;
    }

    size_t na = (size_t)PyArray_SIZE(aa);
    size_t nb = (size_t)PyArray_SIZE(ab);
    if (na == 0 || nb == 0) {
        Py_DECREF(aa); Py_DECREF(ab);
        npy_intp z = 0;
        return PyArray_SimpleNew(1, &z, NPY_DOUBLE);
    }

    size_t out_n = na + nb - 1;
    npy_intp dims[1] = { (npy_intp)out_n };
    const double* __restrict__ pa = (const double*)PyArray_DATA(aa);
    const double* __restrict__ pb = (const double*)PyArray_DATA(ab);

    if (std::min(na, nb) <= 64 || (na * nb) <= 65536) {
        PyObject* py_out = PyArray_SimpleNew(1, dims, NPY_DOUBLE);
        direct_convolve_f64(pa, na, pb, nb, (double*)PyArray_DATA((PyArrayObject*)py_out));
        Py_DECREF(aa); Py_DECREF(ab);
        return py_out;
    }

    bool use_f32 = (out_n <= 8000000);
    if (use_f32) {
        double max_a = 0.0, max_b = 0.0;
        size_t step_a = std::max<size_t>(1, na / 128);
        size_t step_b = std::max<size_t>(1, nb / 128);
        for (size_t i = 0; i < na; i += step_a) {
            double v = std::abs(pa[i]);
            if (!std::isfinite(v)) { use_f32 = false; break; }
            if (v > max_a) max_a = v;
        }
        for (size_t i = 0; i < nb && use_f32; i += step_b) {
            double v = std::abs(pb[i]);
            if (!std::isfinite(v)) { use_f32 = false; break; }
            if (v > max_b) max_b = v;
        }
        if (max_a > 1e10 || max_b > 1e10 || (max_a > 0.0 && max_a < 1e-10) || (max_b > 0.0 && max_b < 1e-10)) {
            use_f32 = false;
        }
    }

    PyObject* py_out = nullptr;
    if (use_f32) {
        auto it = g_plans32.find(out_n);
        if (it == g_plans32.end()) {
            size_t best_N = pick_fastest_n32(out_n);
            it = g_plans32.emplace(std::piecewise_construct, std::forward_as_tuple(out_n), std::forward_as_tuple()).first;
            it->second.init(best_N);
        }
        PlanF32& pl = it->second;
        const size_t N = pl.N;

        float* __restrict__ ba = pl.buf_a;
        float* __restrict__ bb = pl.buf_b;
        for (size_t i = 0; i < na; ++i) ba[i] = (float)pa[i];
        std::memset(ba + na, 0, (N - na) * sizeof(float));
        for (size_t i = 0; i < nb; ++i) bb[i] = (float)pb[i];
        std::memset(bb + nb, 0, (N - nb) * sizeof(float));

        fftwf_execute_dft_r2c(pl.p_fwd, ba, pl.spec_a);
        fftwf_execute_dft_r2c(pl.p_fwd, bb, pl.spec_b);

        const float invN = 1.0f / (float)N;
        const size_t nh = N / 2 + 1;
        float* __restrict__ sa = (float*)pl.spec_a;
        const float* __restrict__ sb = (const float*)pl.spec_b;
        for (size_t i = 0; i < nh; ++i) {
            float ar = sa[2 * i];
            float ai = sa[2 * i + 1];
            float br = sb[2 * i];
            float bi = sb[2 * i + 1];
            sa[2 * i]     = (ar * br - ai * bi) * invN;
            sa[2 * i + 1] = (ar * bi + ai * br) * invN;
        }

        fftwf_execute_dft_c2r(pl.p_inv, pl.spec_a, ba);

        // Return float32 ndarray directly (half memory/page-faults, zero f32->f64 conversion!)
        py_out = PyArray_SimpleNew(1, dims, NPY_FLOAT);
        if (py_out) {
            std::memcpy(PyArray_DATA((PyArrayObject*)py_out), ba, out_n * sizeof(float));
        }
    } else {
        auto it = g_plans64.find(out_n);
        if (it == g_plans64.end()) {
            size_t best_N = candidate_fftw_lens(out_n)[0];
            it = g_plans64.emplace(std::piecewise_construct, std::forward_as_tuple(out_n), std::forward_as_tuple()).first;
            it->second.init(best_N);
        }
        PlanF64& pl = it->second;
        const size_t N = pl.N;

        double* __restrict__ ba = pl.buf_a;
        double* __restrict__ bb = pl.buf_b;
        std::memcpy(ba, pa, na * sizeof(double));
        std::memset(ba + na, 0, (N - na) * sizeof(double));
        std::memcpy(bb, pb, nb * sizeof(double));
        std::memset(bb + nb, 0, (N - nb) * sizeof(double));

        fftw_execute_dft_r2c(pl.p_fwd, ba, pl.spec_a);
        fftw_execute_dft_r2c(pl.p_fwd, bb, pl.spec_b);

        const double invN = 1.0 / (double)N;
        const size_t nh = N / 2 + 1;
        double* __restrict__ sa = (double*)pl.spec_a;
        const double* __restrict__ sb = (const double*)pl.spec_b;
        for (size_t i = 0; i < nh; ++i) {
            double ar = sa[2 * i];
            double ai = sa[2 * i + 1];
            double br = sb[2 * i];
            double bi = sb[2 * i + 1];
            sa[2 * i]     = (ar * br - ai * bi) * invN;
            sa[2 * i + 1] = (ar * bi + ai * br) * invN;
        }

        fftw_execute_dft_c2r(pl.p_inv, pl.spec_a, ba);
        py_out = PyArray_SimpleNew(1, dims, NPY_DOUBLE);
        if (py_out) {
            std::memcpy(PyArray_DATA((PyArrayObject*)py_out), ba, out_n * sizeof(double));
        }
    }

    Py_DECREF(aa);
    Py_DECREF(ab);
    return py_out;
}

static PyMethodDef Methods[] = {
    {"convolve1d", py_convolve1d, METH_VARARGS, "Auto-tuned out-of-place FFTW3f 1D full convolution"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef mod = {
    PyModuleDef_HEAD_INIT, "_conv1d", nullptr, -1, Methods
};

} // namespace

PyMODINIT_FUNC PyInit__conv1d(void) {
    import_array();
    return PyModule_Create(&mod);
}
