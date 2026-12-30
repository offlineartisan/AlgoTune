from typing import Any
from _hh_ext import solve_hh


class Solver:
    def solve(self, problem: dict[str, Any], **kwargs) -> list[float]:
        y0 = problem["y0"]
        p = problem["params"]
        return solve_hh(
            float(problem["t0"]),
            float(problem["t1"]),
            float(y0[0]),
            float(y0[1]),
            float(y0[2]),
            float(y0[3]),
            float(p["C_m"]),
            float(p["g_Na"]),
            float(p["g_K"]),
            float(p["g_L"]),
            float(p["E_Na"]),
            float(p["E_K"]),
            float(p["E_L"]),
            float(p["I_app"]),
        )
