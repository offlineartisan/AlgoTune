from numbers import Real
from typing import Any
import math
import numpy as np
from sklearn.neighbors import KernelDensity, KDTree
from _kde_ext import kde_score_samples

_KERNEL_MAP = {
    "gaussian": 0,
    "tophat": 1,
    "epanechnikov": 2,
    "exponential": 3,
    "linear": 4,
    "cosine": 5,
}


class Solver:
    def __init__(self):
        self._cosine_norm_cache: dict[int, float] = {}
        for d in range(1, 65):
            z = np.zeros((1, d))
            self._cosine_norm_cache[d] = -float(
                KernelDensity(kernel="cosine", bandwidth=1.0).fit(z).score_samples(z)[0]
            )

    def _get_cosine_unit_norm(self, d: int) -> float:
        val = self._cosine_norm_cache.get(d)
        if val is None:
            z = np.zeros((1, d))
            val = -float(
                KernelDensity(kernel="cosine", bandwidth=1.0).fit(z).score_samples(z)[0]
            )
            self._cosine_norm_cache[d] = val
        return val

    def solve(self, problem: dict[str, Any], **kwargs) -> dict[str, Any]:
        try:
            kernel = problem["kernel"]
            kcode = _KERNEL_MAP.get(kernel)
            if kcode is None:
                return {"error": f"Unknown kernel: {kernel}"}
            bw = problem["bandwidth"]
            if not isinstance(bw, Real) or bw <= 0:
                return {"error": "Bandwidth must be positive."}
            bw = float(bw)
            X = problem["data_points"]
            Xq = problem["query_points"]
            if len(Xq) == 0:
                return {"log_density": []}
            if len(X) == 0:
                return {"error": "No data points provided."}
            d = len(X[0])
            # For high-dim cosine, sklearn KDTree has a pruning quirk on -inf queries;
            # skip redundant C++ pass and run KDTree directly.
            if kcode == 5 and d >= 16:
                X_np = np.asarray(X, dtype=np.float64)
                Xq_np = np.asarray(Xq, dtype=np.float64)
                tree = KDTree(X_np)
                arr = (
                    tree.kernel_density(
                        Xq_np,
                        h=bw,
                        kernel=kernel,
                        atol=0.0,
                        rtol=0.0,
                        breadth_first=True,
                        return_log=True,
                    )
                    - math.log(X_np.shape[0])
                )
                return {"log_density": arr}

            cos_norm = self._get_cosine_unit_norm(d) if kcode == 5 else 0.0
            res = kde_score_samples(X, Xq, kcode, bw, cos_norm)
            if res is None:
                return {"error": "Computation error"}

            arr, min_args = res
            bad_mask = None
            if kcode == 0 or kcode == 3:
                if np.any(min_args > 28.0):
                    bad_mask = min_args > 28.0
            elif d >= 16 and np.any(np.isneginf(arr)):
                bad_mask = np.isneginf(arr)

            if bad_mask is not None:
                X_np = np.asarray(X, dtype=np.float64)
                Xq_np = np.asarray(Xq, dtype=np.float64)
                tree = KDTree(X_np)
                arr[bad_mask] = (
                    tree.kernel_density(
                        Xq_np[bad_mask],
                        h=bw,
                        kernel=kernel,
                        atol=0.0,
                        rtol=0.0,
                        breadth_first=True,
                        return_log=True,
                    )
                    - math.log(X_np.shape[0])
                )

            return {"log_density": arr}
        except Exception as e:
            return {"error": str(e)}
