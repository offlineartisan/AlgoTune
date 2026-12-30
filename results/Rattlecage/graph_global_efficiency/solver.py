from _eff_ext import global_efficiency


class Solver:
    def solve(self, problem: dict, **kwargs) -> dict[str, float]:
        return global_efficiency(problem["adjacency_list"])
