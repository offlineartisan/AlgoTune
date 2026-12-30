from typing import Any
from ortools.sat.python import cp_model
from _jssp_fast import solve_jssp


class Solver:
    def solve(self, problem: dict[str, Any]) -> list[list[int]]:
        M = int(problem["num_machines"])
        jobs_data = problem["jobs"]
        if not jobs_data:
            return []

        proven, best_ub, root_lb, best_sched = solve_jssp(M, jobs_data, 80000)
        if proven:
            return best_sched

        # Tight CP-SAT fallback: search strictly for makespan in [root_lb, best_ub - 1]
        horizon = best_ub - 1
        if horizon < root_lb:
            return best_sched

        model = cp_model.CpModel()
        all_starts = {}
        machine_to_intervals: list[list[cp_model.IntervalVar]] = [[] for _ in range(M)]
        last_ends = []

        for j, job in enumerate(jobs_data):
            n_ops = len(job)
            # Precompute job-chain earliest start & latest end
            est = 0
            total_rem = sum(p for _, p in job)
            prev_end = None
            for k, (m, p) in enumerate(job):
                tail = total_rem - p
                lst = horizon - tail - p
                if lst < est:
                    return best_sched  # Infeasible for horizon => best_ub is optimal!
                start = model.NewIntVar(est, lst, "")
                end = model.NewIntVar(est + p, horizon - tail, "")
                iv = model.NewIntervalVar(start, p, end, "")
                all_starts[(j, k)] = start
                machine_to_intervals[m].append(iv)
                if prev_end is not None:
                    model.Add(start >= prev_end)
                prev_end = end
                est += p
                total_rem -= p
            last_ends.append(prev_end)

        for m in range(M):
            if len(machine_to_intervals[m]) > 1:
                model.AddNoOverlap(machine_to_intervals[m])

        makespan = model.NewIntVar(root_lb, horizon, "")
        model.AddMaxEquality(makespan, last_ends)
        model.Minimize(makespan)

        solver = cp_model.CpSolver()
        solver.parameters.num_workers = 1
        status = solver.Solve(model)

        if status == cp_model.OPTIMAL:
            return [[int(solver.Value(all_starts[(j, k)])) for k in range(len(job))] for j, job in enumerate(jobs_data)]
        # INFEASIBLE means no schedule has makespan <= best_ub - 1 => best_sched is optimal!
        return best_sched
