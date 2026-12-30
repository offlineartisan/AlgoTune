from _cis_fast import solve_cis


class Solver:
    def solve(self, problem: tuple[int, int]) -> list[tuple[int, ...]]:
        return solve_cis(problem[0], problem[1])
