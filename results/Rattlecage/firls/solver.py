import numpy as np
from scipy.linalg import lapack
import _firls_ext


_RCOND = float(np.finfo(np.float64).eps)


class Solver:
    def __init__(self):
        self._N = -1
        self._Q = None
        self._jpvt = None
        self._k = None
        self._kn = None
        self._lwork = 0

    def _ensure_bufs(self, N):
        if self._N != N:
            self._N = N
            self._Q = np.empty((N, N), dtype=np.float64, order="F")
            self._jpvt = np.zeros(N, dtype=np.int32)
            self._k = np.arange(2 * N - 1, dtype=np.float64)[:, np.newaxis, np.newaxis]
            self._kn = np.arange(N, dtype=np.float64)
            self._lwork = max(N + 3 * N + 1, 2 * N + 1, 64 * N)

    def solve(self, problem):
        M, edges = problem
        M = int(M)
        f1 = float(edges[0])
        f2 = float(edges[1])
        numtaps = 2 * M + 1
        N = M + 1

        self._ensure_bufs(N)

        # Exact bit-identical q and b matching scipy.signal.firls
        bands = np.array([[0.0, f1], [f2, 1.0]], dtype=np.float64)
        q = np.sum(np.diff(np.sinc(bands * self._k) * bands, axis=2)[:, :, 0], axis=1)
        b = f1 * np.sinc(f1 * self._kn)

        _firls_ext.fill_Q(q, self._Q)

        if N <= 64:
            a, info = lapack.dposv(self._Q, b, overwrite_a=False, overwrite_b=False)
            if info == 0:
                h = np.empty(numtaps, dtype=np.float64)
                h[M] = 2.0 * a[0]
                h[M + 1:] = a[1:]
                h[:M] = a[:0:-1]
                return h

        self._jpvt.fill(0)
        _, a, _, _, _ = lapack.dgelsy(
            self._Q, b, self._jpvt, _RCOND, self._lwork, overwrite_a=True, overwrite_b=True
        )
        h = np.empty(numtaps, dtype=np.float64)
        h[M] = 2.0 * a[0]
        h[M + 1:] = a[1:]
        h[:M] = a[:0:-1]
        return h
