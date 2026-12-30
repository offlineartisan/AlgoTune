from _corr1d_ext import correlate_batch


class Solver:
    def solve(self, problem: list, **kwargs) -> list:
        return correlate_batch(problem)
