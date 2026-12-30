import glob
import os
import numpy as np
import numpy.linalg  # ensure NumPy's openblas64_p is loaded
from _polyreal_ext import init_lapack, solve_poly_real

# Bind NumPy's own loaded OpenBLAS ILP64 shared library for bit-exact dgebal64_ + dhseqr64_
_np_libs = os.path.join(os.path.dirname(np.__file__), "..", "numpy.libs")
for _cand in glob.glob(os.path.join(_np_libs, "libopenblas64*.so*")):
    if init_lapack(os.path.abspath(_cand)):
        break


class Solver:
    def solve(self, problem: list[float], **kwargs) -> list[float]:
        res = solve_poly_real(problem)
        if res is not None:
            return res
        r = np.roots(problem)
        r = np.real(np.real_if_close(r, tol=1e-3))
        return np.sort(r)[::-1].tolist()
