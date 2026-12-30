from typing import Any
from _factor_ext import factor_semiprime


class Solver:
    def solve(self, problem: dict[str, Any], **kwargs) -> dict[str, int]:
        res = factor_semiprime(problem["composite"])
        if res is not None:
            return {"p": res[0], "q": res[1]}
        # Fallback to sympy for rare huge/non-standard cases
        import sympy
        composite = sympy.Integer(problem["composite"])
        factors = [prime for prime, exp in sympy.factorint(composite).items() for _ in range(exp)]
        p, q = sorted(map(int, factors))
        return {"p": p, "q": q}
