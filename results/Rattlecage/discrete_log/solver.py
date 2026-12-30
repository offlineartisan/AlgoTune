from sympy.ntheory.residue_ntheory import discrete_log as _sympy_dlog
from _dlog_ext import discrete_log_64


class Solver:
    def solve(self, problem: dict[str, int], **kwargs) -> dict[str, int]:
        p = problem["p"]
        g = problem["g"]
        h = problem["h"]
        if p < (1 << 63):
            res = discrete_log_64(p, g, h)
            if res is not None:
                return {"x": res}
        return {"x": int(_sympy_dlog(p, h, g))}
