import _fast_rkf


class Solver:
    def solve(self, problem):
        x_hat, w_hat, v_hat = _fast_rkf.solve_rkf(
            problem["A"],
            problem["B"],
            problem["C"],
            problem["y"],
            problem["x_initial"],
            float(problem["tau"]),
            float(problem["M"]),
        )
        return {"x_hat": x_hat, "w_hat": w_hat, "v_hat": v_hat}
