import numpy as np
import _queens_with_obstacles_ext as _ext


class Solver:
    def solve(self, problem: np.ndarray) -> list[tuple[int, int]]:
        res = _ext.solve_queens(problem, 5000000)
        if res is not None:
            return res

        # Clique-based CP-SAT fallback for very large boards
        from ortools.sat.python import cp_model

        n, m = problem.shape
        model = cp_model.CpModel()
        q = {}
        for r in range(n):
            for c in range(m):
                if not problem[r, c]:
                    q[(r, c)] = model.NewBoolVar(f"q_{r}_{c}")

        # AddAtMostOne for row, col, diag1, diag2 segments
        for r in range(n):
            seg = []
            for c in range(m):
                if problem[r, c]:
                    if len(seg) > 1:
                        model.AddAtMostOne(seg)
                    seg = []
                else:
                    seg.append(q[(r, c)])
            if len(seg) > 1:
                model.AddAtMostOne(seg)

        for c in range(m):
            seg = []
            for r in range(n):
                if problem[r, c]:
                    if len(seg) > 1:
                        model.AddAtMostOne(seg)
                    seg = []
                else:
                    seg.append(q[(r, c)])
            if len(seg) > 1:
                model.AddAtMostOne(seg)

        for d in range(-(m - 1), n):
            seg = []
            for r in range(max(0, d), min(n, m + d)):
                c = r - d
                if problem[r, c]:
                    if len(seg) > 1:
                        model.AddAtMostOne(seg)
                    seg = []
                else:
                    seg.append(q[(r, c)])
            if len(seg) > 1:
                model.AddAtMostOne(seg)

        for s in range(n + m - 1):
            seg = []
            for r in range(max(0, s - m + 1), min(n, s + 1)):
                c = s - r
                if problem[r, c]:
                    if len(seg) > 1:
                        model.AddAtMostOne(seg)
                    seg = []
                else:
                    seg.append(q[(r, c)])
            if len(seg) > 1:
                model.AddAtMostOne(seg)

        model.Maximize(sum(q.values()))
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        status = solver.Solve(model)
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return [pos for pos, var in q.items() if solver.Value(var)]
        return []
