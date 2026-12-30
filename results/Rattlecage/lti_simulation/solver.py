from typing import Any
from scipy import signal
from _lti_ext import fast_lsim


class Solver:
    def solve(self, problem: dict[str, Any]) -> dict[str, list[float]]:
        yout = fast_lsim(problem["num"], problem["den"], problem["u"], problem["t"])
        if yout is not None:
            return {"yout": yout}
        system = signal.lti(problem["num"], problem["den"])
        _, y, _ = signal.lsim(system, problem["u"], problem["t"])
        return {"yout": y.tolist()}
