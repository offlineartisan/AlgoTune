from ortools.sat.python import cp_model
import _setcover


def _fallback_solve(n, sets, conflicts):
    model = cp_model.CpModel()
    set_vars = [model.NewBoolVar(f"s_{i}") for i in range(len(sets))]
    obj_to_sets = [[] for _ in range(n)]
    for i, s in enumerate(sets):
        for o in s:
            obj_to_sets[o].append(set_vars[i])
    for o in range(n):
        model.AddBoolOr(obj_to_sets[o])
    for c in conflicts:
        model.AddAtMostOne(set_vars[i] for i in c)
    model.Minimize(sum(set_vars))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    status = solver.Solve(model)
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return [i for i in range(len(sets)) if solver.Value(set_vars[i]) == 1]
    raise ValueError("No feasible solution found.")


class Solver:
    def solve(self, problem):
        n, sets, conflicts = problem
        res = _setcover.solve_setcover(int(n), sets, conflicts)
        if res is not None:
            return res
        return _fallback_solve(int(n), sets, conflicts)
