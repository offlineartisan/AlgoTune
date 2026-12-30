from typing import Any
from _mwis_ext import solve_mwis


class Solver:
    def solve(self, problem: dict[str, list], **kwargs) -> list[int]:
        res = solve_mwis(problem["adj_matrix"], problem["weights"])
        if res is not None:
            return res
        # Fallback to OR-Tools CP-SAT for connected components > 64 vertices
        from ortools.sat.python import cp_model
        adj_matrix = problem["adj_matrix"]
        weights = problem["weights"]
        n = len(adj_matrix)
        model = cp_model.CpModel()
        nodes = [model.NewBoolVar(f"x_{i}") for i in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if adj_matrix[i][j]:
                    model.Add(nodes[i] + nodes[j] <= 1)
        model.Maximize(sum(weights[i] * nodes[i] for i in range(n)))
        solver = cp_model.CpSolver()
        status = solver.Solve(model)
        if status == cp_model.OPTIMAL:
            return [i for i in range(n) if solver.Value(nodes[i])]
        return []
