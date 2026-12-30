from typing import Any
import numpy as np
from scipy.odr import __odrpack as _odrpack
from _odr_ext import unpack_4_lists, linear_fcn

_BETA0 = np.array([0.0, 1.0], dtype=np.float64)


class Solver:
    def solve(self, problem: dict[str, Any]) -> dict[str, Any]:
        x, y, sx, sy = unpack_4_lists(
            problem["x"], problem["y"], problem["sx"], problem["sy"]
        )
        # Must use np.power(sd, 2) to match RealData._sd2wt bit-for-bit
        we = 1.0 / np.power(sy, 2)
        wd = 1.0 / np.power(sx, 2)
        # job=100 skips final covariance recomputation while keeping identical beta
        res = _odrpack.odr(
            linear_fcn,
            _BETA0,
            y,
            x,
            we=we,
            wd=wd,
            job=100,
            ndigit=14,
            full_output=0,
        )
        return {"beta": res[0].tolist()}
