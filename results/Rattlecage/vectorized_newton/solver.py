import _vnewton_ext


class Solver:
    def solve(self, problem):
        roots = _vnewton_ext.solve_vnewton(problem["x0"], problem["a0"], problem["a1"])
        if roots is None:
            return {"roots": []}
        return {"roots": roots}
