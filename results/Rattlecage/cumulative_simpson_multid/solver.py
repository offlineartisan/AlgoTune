import numpy as np
import _csimp_ext


class Solver:
    def __init__(self):
        self._buf = None
        self._buf_shape = None

    def solve(self, problem):
        y2 = problem["y2"]
        dx = float(problem["dx"])
        if not isinstance(y2, np.ndarray):
            y2 = np.asarray(y2, dtype=np.float64)
        out_shape = y2.shape[:-1] + (max(0, y2.shape[-1] - 1),)
        if y2.shape[-1] < 2:
            return np.empty(out_shape, dtype=np.float64)
        if self._buf_shape != out_shape:
            self._buf = np.empty(out_shape, dtype=np.float64)
            self._buf_shape = out_shape
        return _csimp_ext.cum_simpson(y2, dx, self._buf)
