from typing import Any
from _vrp_ext import solve_vrp_fast


class Solver:
    def solve(self, problem: dict[str, Any], **kwargs) -> list[list[int]]:
        D = problem["D"]
        K = int(problem["K"])
        depot = int(problem["depot"])
        res = solve_vrp_fast(D, K, depot)
        if res is not None:
            return res

        # Fallback to CP-SAT if B&B ever hits node budget
        from ortools.sat.python import cp_model
        n = len(D)
        model = cp_model.CpModel()
        x = {(i, j): model.NewBoolVar(f"x_{i}_{j}") for i in range(n) for j in range(n) if i != j}
        for i in range(n):
            if i == depot:
                continue
            model.Add(sum(x[(j, i)] for j in range(n) if j != i) == 1)
            model.Add(sum(x[(i, j)] for j in range(n) if j != i) == 1)
        model.Add(sum(x[(depot, j)] for j in range(n) if j != depot) == K)
        model.Add(sum(x[(i, depot)] for i in range(n) if i != depot) == K)
        u = {i: model.NewIntVar(1, n - 1, f"u_{i}") for i in range(n) if i != depot}
        for i in range(n):
            if i == depot:
                continue
            for j in range(n):
                if j == depot or i == j:
                    continue
                model.Add(u[i] + 1 <= u[j] + (n - 1) * (1 - x[(i, j)]))
        model.Minimize(sum(D[i][j] * x[(i, j)] for i, j in x))
        solver = cp_model.CpSolver()
        status = solver.Solve(model)
        if status == cp_model.OPTIMAL:
            routes = []
            for j in range(n):
                if j != depot and solver.Value(x[(depot, j)]) == 1:
                    route = [depot, j]
                    cur = j
                    while cur != depot:
                        for k in range(n):
                            if cur != k and solver.Value(x[(cur, k)]) == 1:
                                route.append(k)
                                cur = k
                                break
                    routes.append(route)
            return routes
        return []
