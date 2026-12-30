from _twoeig_ext import two_eigs_around_zero


class Solver:
    def solve(self, problem: dict[str, list[list[float]]], **kwargs) -> list[float]:
        return two_eigs_around_zero(problem["matrix"])
