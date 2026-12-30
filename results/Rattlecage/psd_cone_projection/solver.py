import _fast_psd


class Solver:
    def solve(self, problem):
        return {"X": _fast_psd.psd_project(problem["A"])}
