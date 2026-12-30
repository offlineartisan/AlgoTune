from typing import Any
import numpy as np
from sklearn.linear_model import QuantileRegressor
from _qr_fast import solve_qr_ipm


class Solver:
    def solve(self, problem: dict[str, Any]) -> dict[str, Any]:
        res = solve_qr_ipm(
            problem["X"],
            problem["y"],
            float(problem["quantile"]),
            bool(problem["fit_intercept"]),
        )
        if res is not None:
            return res
        # Fallback for rank-deficient / degenerate cases
        X = np.asarray(problem["X"], dtype=np.float64)
        y = np.asarray(problem["y"], dtype=np.float64)
        model = QuantileRegressor(
            quantile=problem["quantile"],
            alpha=0.0,
            fit_intercept=problem["fit_intercept"],
            solver="highs",
        )
        model.fit(X, y)
        return {
            "coef": model.coef_.tolist(),
            "intercept": [float(model.intercept_)],
            "predictions": model.predict(X).tolist(),
        }
