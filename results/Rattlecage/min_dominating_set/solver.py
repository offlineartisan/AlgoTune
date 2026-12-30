from ortools.sat.python import cp_model
from _mds_fast import solve_mds


class Solver:
    def solve(self, problem: list[list[int]]) -> list[int]:
        res = solve_mds(problem)
        if res is not None:
            return res
        # Fallback for graphs with > 64 vertices
        n = len(problem)
        model = cp_model.CpModel()
        nodes = [model.NewBoolVar(f"x_{i}") for i in range(n)]
        for i in range(n):
            neighbors = [nodes[i]] + [nodes[j] for j in range(n) if problem[i][j] == 1]
            model.AddBoolOr(neighbors)
        model.Minimize(sum(nodes))
        solver = cp_model.CpSolver()
        solver.parameters.num_workers = 1
        status = solver.Solve(model)
        if status == cp_model.OPTIMAL:
            return [i for i in range(n) if solver.Value(nodes[i]) == 1]
        return []
