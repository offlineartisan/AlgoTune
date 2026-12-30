#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MAX_N 64

typedef struct {
    uint64_t g;
    uint64_t h;
} Bidomain;

typedef struct {
    uint64_t adjG[MAX_N];
    uint64_t adjH[MAX_N];
    int best_size;
    int best_g[MAX_N];
    int best_h[MAX_N];
    int cur_g[MAX_N];
    int cur_h[MAX_N];
} McSplitCtx;

static void mcsplit_search(McSplitCtx *ctx, Bidomain *domains, int ndom, int cur_size) {
    if (cur_size > ctx->best_size) {
        ctx->best_size = cur_size;
        memcpy(ctx->best_g, ctx->cur_g, (size_t)cur_size * sizeof(int));
        memcpy(ctx->best_h, ctx->cur_h, (size_t)cur_size * sizeof(int));
    }

    int bound = cur_size;
    int best_dom = -1;
    int best_score = 1000000;
    int best_gcnt = 1000000;

    for (int i = 0; i < ndom; i++) {
        int gc = __builtin_popcountll(domains[i].g);
        int hc = __builtin_popcountll(domains[i].h);
        bound += (gc < hc) ? gc : hc;
        int sc = (gc > hc) ? gc : hc;
        if (sc < best_score || (sc == best_score && gc < best_gcnt)) {
            best_score = sc;
            best_gcnt = gc;
            best_dom = i;
        }
    }

    if (bound <= ctx->best_size || best_dom < 0) return;

    /* Pick first vertex v in G of best_dom (vertices are pre-sorted by priority) */
    uint64_t gmask = domains[best_dom].g;
    int v = __builtin_ctzll(gmask);
    uint64_t v_bit = 1ULL << v;
    uint64_t v_adj = ctx->adjG[v];

    /* Temporarily remove v from best_dom */
    domains[best_dom].g ^= v_bit;

    uint64_t hmask = domains[best_dom].h;
    Bidomain next_doms[MAX_N * 2];

    while (hmask) {
        int w = __builtin_ctzll(hmask);
        uint64_t w_bit = 1ULL << w;
        hmask ^= w_bit;
        uint64_t w_adj = ctx->adjH[w];

        int nnext = 0;
        int nbound = cur_size + 1;
        for (int i = 0; i < ndom; i++) {
            uint64_t gd = domains[i].g;
            if (!gd) continue;
            uint64_t hd = domains[i].h & ~w_bit;
            if (!hd) continue;

            uint64_t g1 = gd & v_adj;
            uint64_t h1 = hd & w_adj;
            if (g1 && h1) {
                next_doms[nnext].g = g1;
                next_doms[nnext].h = h1;
                nnext++;
                int c1 = __builtin_popcountll(g1);
                int c2 = __builtin_popcountll(h1);
                nbound += (c1 < c2) ? c1 : c2;
            }

            uint64_t g0 = gd & ~v_adj;
            uint64_t h0 = hd & ~w_adj;
            if (g0 && h0) {
                next_doms[nnext].g = g0;
                next_doms[nnext].h = h0;
                nnext++;
                int c1 = __builtin_popcountll(g0);
                int c2 = __builtin_popcountll(h0);
                nbound += (c1 < c2) ? c1 : c2;
            }
        }

        if (nbound > ctx->best_size) {
            ctx->cur_g[cur_size] = v;
            ctx->cur_h[cur_size] = w;
            mcsplit_search(ctx, next_doms, nnext, cur_size + 1);
        }
    }

    /* Branch: do not map v */
    if (bound - 1 > ctx->best_size || __builtin_popcountll(domains[best_dom].g) >= __builtin_popcountll(domains[best_dom].h)) {
        if (domains[best_dom].g == 0) {
            /* Swap with last domain */
            Bidomain saved = domains[best_dom];
            domains[best_dom] = domains[ndom - 1];
            mcsplit_search(ctx, domains, ndom - 1, cur_size);
            domains[ndom - 1] = domains[best_dom];
            domains[best_dom] = saved;
        } else {
            mcsplit_search(ctx, domains, ndom, cur_size);
        }
    }

    /* Restore v */
    domains[best_dom].g |= v_bit;
}

static PyObject *solve_mcs(PyObject *self, PyObject *args) {
    PyObject *A_obj, *B_obj;
    if (!PyArg_ParseTuple(args, "OO", &A_obj, &B_obj)) return NULL;

    Py_ssize_t n = PyObject_Length(A_obj);
    Py_ssize_t m = PyObject_Length(B_obj);
    if (n < 0 || m < 0) return NULL;
    if (n == 0 || m == 0) return PyList_New(0);
    if (n > MAX_N || m > MAX_N) Py_RETURN_NONE;

    uint64_t rawA[MAX_N] = {0}, rawB[MAX_N] = {0};
    int degA[MAX_N] = {0}, degB[MAX_N] = {0};

    PyObject *seqA = PySequence_Fast(A_obj, "A");
    PyObject *seqB = PySequence_Fast(B_obj, "B");
    if (!seqA || !seqB) { Py_XDECREF(seqA); Py_XDECREF(seqB); return NULL; }

    PyObject **rowsA = PySequence_Fast_ITEMS(seqA);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *row = PySequence_Fast(rowsA[i], "A row");
        if (!row) { Py_DECREF(seqA); Py_DECREF(seqB); return NULL; }
        PyObject **it = PySequence_Fast_ITEMS(row);
        uint64_t mask = 0;
        for (Py_ssize_t j = 0; j < n; j++) {
            if (i != j && PyLong_AsLong(it[j])) mask |= (1ULL << j);
        }
        rawA[i] = mask;
        degA[i] = __builtin_popcountll(mask);
        Py_DECREF(row);
    }

    PyObject **rowsB = PySequence_Fast_ITEMS(seqB);
    for (Py_ssize_t i = 0; i < m; i++) {
        PyObject *row = PySequence_Fast(rowsB[i], "B row");
        if (!row) { Py_DECREF(seqA); Py_DECREF(seqB); return NULL; }
        PyObject **it = PySequence_Fast_ITEMS(row);
        uint64_t mask = 0;
        for (Py_ssize_t j = 0; j < m; j++) {
            if (i != j && PyLong_AsLong(it[j])) mask |= (1ULL << j);
        }
        rawB[i] = mask;
        degB[i] = __builtin_popcountll(mask);
        Py_DECREF(row);
    }
    Py_DECREF(seqA);
    Py_DECREF(seqB);

    /* Sort vertices of G and H by descending degree (or extreme degree) */
    int ordA[MAX_N], ordB[MAX_N], invA[MAX_N], invB[MAX_N];
    for (int i = 0; i < (int)n; i++) ordA[i] = i;
    for (int i = 0; i < (int)m; i++) ordB[i] = i;

    for (int i = 1; i < (int)n; i++) {
        int key = ordA[i], j = i - 1;
        while (j >= 0 && degA[ordA[j]] < degA[key]) { ordA[j + 1] = ordA[j]; j--; }
        ordA[j + 1] = key;
    }
    for (int i = 1; i < (int)m; i++) {
        int key = ordB[i], j = i - 1;
        while (j >= 0 && degB[ordB[j]] < degB[key]) { ordB[j + 1] = ordB[j]; j--; }
        ordB[j + 1] = key;
    }
    for (int i = 0; i < (int)n; i++) invA[ordA[i]] = i;
    for (int i = 0; i < (int)m; i++) invB[ordB[i]] = i;

    McSplitCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    for (int i = 0; i < (int)n; i++) {
        uint64_t orig = rawA[ordA[i]];
        uint64_t mapped = 0;
        while (orig) {
            int j = __builtin_ctzll(orig);
            orig &= orig - 1;
            mapped |= (1ULL << invA[j]);
        }
        ctx.adjG[i] = mapped;
    }
    for (int i = 0; i < (int)m; i++) {
        uint64_t orig = rawB[ordB[i]];
        uint64_t mapped = 0;
        while (orig) {
            int j = __builtin_ctzll(orig);
            orig &= orig - 1;
            mapped |= (1ULL << invB[j]);
        }
        ctx.adjH[i] = mapped;
    }

    Bidomain init_dom;
    init_dom.g = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);
    init_dom.h = (m == 64) ? ~0ULL : ((1ULL << m) - 1ULL);

    mcsplit_search(&ctx, &init_dom, 1, 0);

    PyObject *out = PyList_New(ctx.best_size);
    if (!out) return NULL;
    for (int i = 0; i < ctx.best_size; i++) {
        PyObject *tup = PyTuple_New(2);
        PyTuple_SET_ITEM(tup, 0, PyLong_FromLong(ordA[ctx.best_g[i]]));
        PyTuple_SET_ITEM(tup, 1, PyLong_FromLong(ordB[ctx.best_h[i]]));
        PyList_SET_ITEM(out, i, tup);
    }
    return out;
}

static PyMethodDef methods[] = {
    {"solve_mcs", solve_mcs, METH_VARARGS, "Fast bitset McSplit exact MCS"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_mcs_ext",
    NULL,
    -1,
    methods
};

PyMODINIT_FUNC PyInit__mcs_ext(void) {
    return PyModule_Create(&moduledef);
}
