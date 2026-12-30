from typing import Any
from _fftconv_ext import fft_convolve


class Solver:
    def solve(self, problem: dict[str, Any]) -> dict[str, Any]:
        mode = problem.get("mode", "full")
        res = fft_convolve(problem["signal_x"], problem["signal_y"], mode)
        return {"convolution": res}
