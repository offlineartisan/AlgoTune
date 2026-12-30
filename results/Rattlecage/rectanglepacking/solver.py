from typing import Any
from ortools.sat.python import cp_model
from _rectpack_ext import solve_rectpack


class Solver:
    def solve(self, problem: Any) -> list[tuple[int, int, int, bool]]:
        W = problem[0]
        H = problem[1]
        rects = problem[2]
        res = solve_rectpack(W, H, rects)
        if res is not None:
            return res

        # CP-SAT fallback with AddNoOverlap2D for large n > 16
        model = cp_model.CpModel()
        n = len(rects)
        placed = []
        x_vars = []
        y_vars = []
        rot_vars = []
        x_intervals = []
        y_intervals = []

        for i, r in enumerate(rects):
            w, h, rot = r[0], r[1], r[2]
            p0 = model.new_bool_var(f"p0_{i}")
            fit0 = (w <= W and h <= H)
            fit1 = (rot and w != h and h <= W and w <= H)
            if not fit0:
                model.add(p0 == 0)
            if fit1:
                p1 = model.new_bool_var(f"p1_{i}")
                p = model.new_bool_var(f"p_{i}")
                model.add(p0 + p1 == p)
                x0 = model.new_int_var(0, max(0, W - w), f"x0_{i}")
                y0 = model.new_int_var(0, max(0, H - h), f"y0_{i}")
                x1 = model.new_int_var(0, max(0, W - h), f"x1_{i}")
                y1 = model.new_int_var(0, max(0, H - w), f"y1_{i}")
                x_intervals.append(model.new_optional_fixed_size_interval_var(x0, w, p0, f"xi0_{i}"))
                y_intervals.append(model.new_optional_fixed_size_interval_var(y0, h, p0, f"yi0_{i}"))
                x_intervals.append(model.new_optional_fixed_size_interval_var(x1, h, p1, f"xi1_{i}"))
                y_intervals.append(model.new_optional_fixed_size_interval_var(y1, w, p1, f"yi1_{i}"))
                placed.append((i, p0, p1, x0, y0, x1, y1))
            elif fit0:
                x0 = model.new_int_var(0, max(0, W - w), f"x0_{i}")
                y0 = model.new_int_var(0, max(0, H - h), f"y0_{i}")
                x_intervals.append(model.new_optional_fixed_size_interval_var(x0, w, p0, f"xi0_{i}"))
                y_intervals.append(model.new_optional_fixed_size_interval_var(y0, h, p0, f"yi0_{i}"))
                placed.append((i, p0, None, x0, y0, None, None))

        model.add_no_overlap_2d(x_intervals, y_intervals)
        obj_terms = []
        for item in placed:
            obj_terms.append(item[1])
            if item[2] is not None:
                obj_terms.append(item[2])
        model.maximize(sum(obj_terms))

        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        status = solver.solve(model)
        out = []
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            for i, p0, p1, x0, y0, x1, y1 in placed:
                if solver.value(p0):
                    out.append((i, solver.value(x0), solver.value(y0), False))
                elif p1 is not None and solver.value(p1):
                    out.append((i, solver.value(x1), solver.value(y1), True))
        return out
