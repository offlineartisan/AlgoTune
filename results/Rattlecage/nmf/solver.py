import numpy as np
import sklearn.decomposition
from _nmf_ext import nmf_fast


class Solver:
    def solve(self, problem):
        try:
            X = problem["X"]
            r = int(problem["n_components"])
            if isinstance(X, list):
                res = nmf_fast(X, r)
                if res is not None:
                    return {"W": res[0], "H": res[1]}
            X_arr = np.asarray(X, dtype=float)
            res = nmf_fast(X_arr.tolist(), r)
            if res is not None:
                return {"W": res[0], "H": res[1]}
            model = sklearn.decomposition.NMF(n_components=r, init="random", random_state=0)
            W = model.fit_transform(X_arr)
            H = model.components_
            return {"W": W.tolist(), "H": H.tolist()}
        except Exception:
            n_components = problem["n_components"]
            n, d = np.array(problem["X"]).shape
            return {
                "W": np.zeros((n, n_components), dtype=float).tolist(),
                "H": np.zeros((n_components, d), dtype=float).tolist(),
            }
