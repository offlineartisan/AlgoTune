from scipy.integrate import tanhsinh
from scipy.special import wright_bessel
import _ew_int_ext


class Solver:
    def solve(self, problem):
        a = problem["a"]
        b = problem["b"]
        lower = problem["lower"]
        upper = problem["upper"]
        res = _ew_int_ext.integrate_batch(a, b, lower, upper)
        if res is not None:
            return {"result": res}
        out = tanhsinh(wright_bessel, lower, upper, args=(a, b))
        return {"result": out.integral.tolist()}
