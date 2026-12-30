#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdlib.h>
#include <stdint.h>

#define PI_L 3.141592653589793238462643383279502884L
#define TWO_PI_L 6.283185307179586476925286766559005768L
#define INV_TWO_PI 0.159154943091895335768883763372514362

#define TABLE_SIZE 65536
static long double g_log[TABLE_SIZE];
static double g_inv_sqrt[TABLE_SIZE];
static int g_table_init = 0;

static void init_tables(void) {
    if (g_table_init) return;
    g_log[0] = 0.0L;
    g_inv_sqrt[0] = 0.0;
    for (int k = 1; k < TABLE_SIZE; k++) {
        g_log[k] = logl((long double)k);
        g_inv_sqrt[k] = 1.0 / sqrt((double)k);
    }
    g_table_init = 1;
}

static inline long double siegel_theta(long double t) {
    long double inv_t = 1.0L / t;
    long double inv_t2 = inv_t * inv_t;
    long double half_t = 0.5L * t;
    long double res = half_t * (logl(t / TWO_PI_L) - 1.0L) - PI_L * 0.125L;
    res += inv_t * (1.0L / 48.0L
           + inv_t2 * (7.0L / 5760.0L
           + inv_t2 * (31.0L / 80640.0L
           + inv_t2 * (127.0L / 430080.0L
           + inv_t2 * (511.0L / 1216512.0L)))));
    return res;
}

static inline double siegel_theta_deriv(double t) {
    double inv_t2 = 1.0 / (t * t);
    return 0.5 * log(t * INV_TWO_PI) - inv_t2 * (1.0 / 48.0 + inv_t2 * (7.0 / 1920.0));
}

/* Solve theta(g) = k * pi via Newton's method */
static double grampoint(int64_t k) {
    long double target = (long double)k * PI_L;
    /* Asymptotic initial guess */
    double u = (double)k + 0.125;
    double g;
    if (u <= 1.0) {
        g = 17.8455995405;
    } else {
        double x = 2.0 * M_PI * u;
        double lx = log(x / (2.0 * M_PI * M_E));
        if (lx < 1.0) lx = 1.0;
        g = x / lx;
        /* One Lambert-W refinement */
        for (int i = 0; i < 2; i++) {
            double f = 0.5 * g * (log(g * INV_TWO_PI) - 1.0) - M_PI * u;
            double df = 0.5 * log(g * INV_TWO_PI);
            g -= f / df;
        }
    }
    long double gl = (long double)g;
    for (int iter = 0; iter < 8; iter++) {
        long double err = siegel_theta(gl) - target;
        double deriv = siegel_theta_deriv((double)gl);
        long double step = err / (long double)deriv;
        gl -= step;
        if (fabsl(step) < 1e-15L * gl) break;
    }
    return (double)gl;
}

/* Compute C0(p) = cos(2*pi*(p^2 - p - 1/16)) / cos(2*pi*p) and C1(p) = -Psi'''(p)/(96*pi^2) */
static inline double eval_psi(double p) {
    /* Symmetry: Psi(1 - p) = Psi(p). Map to [0, 0.5]. */
    if (p > 0.5) p = 1.0 - p;
    double d = p - 0.25;
    if (fabs(d) > 1e-3) {
        return cos(2.0 * M_PI * (p * p - p - 0.0625)) / cos(2.0 * M_PI * p);
    }
    /* Near p = 0.25: 2*pi*(p^2 - p - 1/16) = -pi/2 + 2*pi*(d^2 - 0.5*d)
     * cos(-pi/2 + u) = sin(u), cos(pi/2 + 2*pi*d) = -sin(2*pi*d)
     * So Psi(0.25 + d) = -sin(2*pi*(d^2 - 0.5*d)) / sin(2*pi*d)
     *                  = sin(pi*d - 2*pi*d^2) / sin(2*pi*d).
     * For small d, use sin(x)/x series! */
    if (fabs(d) < 1e-8) {
        return 0.5 - d;
    }
    return sin(M_PI * d * (1.0 - 2.0 * d)) / sin(2.0 * M_PI * d);
}

/* High-accuracy Riemann-Siegel Z(t) for t >= 100 */
static double siegel_z(double t) {
    long double tl = (long double)t;
    long double th = siegel_theta(tl);
    double a = sqrt(t * INV_TWO_PI);
    int N = (int)floor(a);
    double p = a - (double)N;

    double sum = 0.0;
    int limit = N < TABLE_SIZE ? N : TABLE_SIZE - 1;
    for (int k = 1; k <= limit; k++) {
        long double phase = th - tl * g_log[k];
        /* Reduce phase mod 2*pi in long double */
        long double turns = floorl(phase / TWO_PI_L);
        double phi = (double)(phase - turns * TWO_PI_L);
        sum += g_inv_sqrt[k] * cos(phi);
    }
    for (int k = limit + 1; k <= N; k++) {
        long double phase = th - tl * logl((long double)k);
        long double turns = floorl(phase / TWO_PI_L);
        double phi = (double)(phase - turns * TWO_PI_L);
        sum += cos(phi) / sqrt((double)k);
    }
    double z = 2.0 * sum;

    /* C0 and C1 remainder terms (C1 via 4-point finite diff of Psi is tiny and exact to ~1e-8) */
    double c0 = eval_psi(p);
    double h = 1e-3;
    double psi_m2 = eval_psi(p - 2.0 * h);
    double psi_m1 = eval_psi(p - h);
    double psi_p1 = eval_psi(p + h);
    double psi_p2 = eval_psi(p + 2.0 * h);
    double psi3 = (psi_p2 - 2.0 * psi_p1 + 2.0 * psi_m1 - psi_m2) / (2.0 * h * h * h);
    double c1 = -psi3 / (96.0 * M_PI * M_PI);

    double inv_sqrt_a = 1.0 / sqrt(a);
    double rem = inv_sqrt_a * (c0 + c1 / a);
    if ((N - 1) & 1) rem = -rem;
    return z + rem;
}

static inline int count_variations(const double *V, int len) {
    int cnt = 0;
    for (int i = 1; i < len; i++) {
        if ((V[i - 1] < 0.0 && V[i] > 0.0) || (V[i - 1] > 0.0 && V[i] < 0.0)) cnt++;
    }
    return cnt;
}

/* Returns -1 if fallback to mpmath.mp.nzeros is required */
static PyObject *fast_nzeros(PyObject *self, PyObject *args) {
    double t;
    if (!PyArg_ParseTuple(args, "d", &t)) return NULL;

    if (t < 14.1347251417347) {
        return PyLong_FromLong(0);
    }
    /* For very small t or very huge t (near Rosser exceptions at n~14M), fallback */
    if (t < 100.0 || t > 1e7) {
        return PyLong_FromLong(-1);
    }

    init_tables();

    long double th_t = siegel_theta((long double)t);
    long double x = th_t / PI_L;
    int64_t k = (int64_t)floorl(x);
    /* Safety margin near Gram point boundary */
    if (fabsl(x - (long double)k) < 1e-10L || fabsl((long double)(k + 1) - x) < 1e-10L) {
        return PyLong_FromLong(-1);
    }
    if (k + 2 >= 13000000) {
        return PyLong_FromLong(-1);
    }

    /* Safety threshold for Z(t) sign certainty:
     * With C0+C1, error in Z(t) is < 5 * a^(-5/2). Multiply by 20 for safety. */
    double a_t = sqrt(t * INV_TWO_PI);
    double z_tol = 100.0 / (a_t * a_t * sqrt(a_t));
    if (z_tol < 1e-6) z_tol = 1e-6;

    double zt = siegel_z(t);
    if (fabs(zt) <= z_tol) {
        return PyLong_FromLong(-1);
    }

    /* Find Rosser/Gram block [n1, n2] containing [k, k+1] */
    /* A Gram point g_m is good if (-1)^m * Z(g_m) > 0 */
    double T_left[64], V_left[64];
    double T_right[64], V_right[64];
    int n_left = 0, n_right = 0;

    int64_t n1 = k;
    while (1) {
        if (n_left >= 60) return PyLong_FromLong(-1);
        double gm = grampoint(n1);
        double zm = siegel_z(gm);
        if (fabs(zm) <= z_tol) return PyLong_FromLong(-1);
        T_left[n_left] = gm;
        V_left[n_left] = zm;
        n_left++;
        double good = ((n1 & 1) ? -zm : zm);
        if (good > 0.0) break;
        n1--;
    }

    int64_t n2 = k + 1;
    while (1) {
        if (n_right >= 60) return PyLong_FromLong(-1);
        double gm = grampoint(n2);
        double zm = siegel_z(gm);
        if (fabs(zm) <= z_tol) return PyLong_FromLong(-1);
        T_right[n_right] = gm;
        V_right[n_right] = zm;
        n_right++;
        double good = ((n2 & 1) ? -zm : zm);
        if (good > 0.0) break;
        n2++;
    }

    int block_zeros = (int)(n2 - n1);
    if (block_zeros == 1) {
        /* Standard good Gram interval [g_k, g_{k+1}] */
        double b = V_left[0]; /* Z(g_k) */
        int64_t ans = (zt * b > 0.0) ? (k + 1) : (k + 2);
        return PyLong_FromLongLong(ans);
    }

    /* Assemble T and V arrays for the Gram block [g_n1, ..., g_n2] */
    int cap = 4096;
    double *T = (double *)malloc((size_t)cap * sizeof(double));
    double *V = (double *)malloc((size_t)cap * sizeof(double));
    double *newT = (double *)malloc((size_t)cap * sizeof(double));
    double *newV = (double *)malloc((size_t)cap * sizeof(double));
    if (!T || !V || !newT || !newV) {
        free(T); free(V); free(newT); free(newV);
        PyErr_NoMemory();
        return NULL;
    }

    int len = 0;
    for (int i = n_left - 1; i >= 0; i--) {
        T[len] = T_left[i];
        V[len] = V_left[i];
        len++;
    }
    for (int i = 0; i < n_right; i++) {
        T[len] = T_right[i];
        V[len] = V_right[i];
        len++;
    }

    int vars = count_variations(V, len);
    int loop = 0;
    while (vars < block_zeros && loop < 10) {
        if (2 * len >= cap) {
            free(T); free(V); free(newT); free(newV);
            return PyLong_FromLong(-1);
        }
        int nlen = 0;
        newT[nlen] = T[0];
        newV[nlen] = V[0];
        nlen++;
        for (int i = 1; i < len; i++) {
            double a_pt = T[i - 1], b_pt = T[i];
            double va = V[i - 1], vb = V[i];
            double mid;
            if (va * vb > 0.0) {
                double alpha = sqrt(vb / va);
                mid = (alpha * a_pt + b_pt) / (alpha + 1.0);
            } else {
                mid = 0.5 * (a_pt + b_pt);
            }
            double vm = siegel_z(mid);
            if (fabs(vm) <= z_tol) {
                free(T); free(V); free(newT); free(newV);
                return PyLong_FromLong(-1);
            }
            newT[nlen] = mid;
            newV[nlen] = vm;
            nlen++;
            newT[nlen] = b_pt;
            newV[nlen] = vb;
            nlen++;
        }
        double *tmpT = T; T = newT; newT = tmpT;
        double *tmpV = V; V = newV; newV = tmpV;
        len = nlen;
        vars = count_variations(V, len);
        loop++;
    }

    if (vars != block_zeros) {
        free(T); free(V); free(newT); free(newV);
        return PyLong_FromLong(-1);
    }

    /* Count sign changes up to t (matches mpmath.count_to) */
    int n_before = 0;
    for (int i = 0; i < len - 1; i++) {
        if (T[i + 1] <= t) {
            if (V[i] * V[i + 1] < 0.0) n_before++;
        } else {
            /* t is in (T[i], T[i+1]) */
            if (V[i] * zt < 0.0) n_before++;
            break;
        }
    }

    free(T); free(V); free(newT); free(newV);
    return PyLong_FromLongLong(n1 + 1 + n_before);
}

static PyMethodDef methods[] = {
    {"fast_nzeros", fast_nzeros, METH_VARARGS, "Fast Riemann zeta zero counter"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_zeta_ext",
    NULL,
    -1,
    methods
};

PyMODINIT_FUNC PyInit__zeta_ext(void) {
    init_tables();
    return PyModule_Create(&moduledef);
}
