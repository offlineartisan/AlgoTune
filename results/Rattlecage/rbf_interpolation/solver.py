import numpy as np
from scipy.interpolate import RBFInterpolator
from _rbf_ext import rbf_solve_predict

_KERNEL_MAP = {
    "linear": (0, 0),
    "thin_plate_spline": (1, 1),
    "cubic": (2, 1),
    "quintic": (3, 2),
    "multiquadric": (4, 0),
    "inverse_multiquadric": (5, 0),
    "inverse_quadratic": (6, 0),
    "gaussian": (7, 0),
}

_SCALE_INVARIANT = {"linear", "thin_plate_spline", "cubic", "quintic"}


class Solver:
    def solve(self, problem):
        x_train = np.asarray(problem["x_train"], dtype=np.float64)
        y_train = np.asarray(problem["y_train"], dtype=np.float64).ravel()
        x_test = np.asarray(problem["x_test"], dtype=np.float64)

        cfg = problem.get("rbf_config", {})
        kernel = (cfg.get("kernel") or "thin_plate_spline").lower()
        epsilon = cfg.get("epsilon")
        smoothing = cfg.get("smoothing", 0.0)
        degree = cfg.get("degree")

        if kernel in _KERNEL_MAP and np.isscalar(smoothing):
            ktype, default_deg = _KERNEL_MAP[kernel]
            eps = 1.0 if (epsilon is None and kernel in _SCALE_INVARIANT) else float(epsilon)
            deg = default_deg if degree is None else int(degree)
            if deg in (-1, 0, 1, 2):
                res = rbf_solve_predict(x_train, y_train, x_test, ktype, eps, deg, float(smoothing))
                if res is not None:
                    return {"y_pred": res}

        rbf = RBFInterpolator(x_train, y_train, kernel=kernel, epsilon=epsilon, smoothing=smoothing)
        return {"y_pred": rbf(x_test).tolist()}
