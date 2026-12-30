import numpy as np
from scipy.spatial import Delaunay as SciPyDelaunay
import _delaunay


class Solver:
    def solve(self, problem):
        pts = problem["points"]
        res = _delaunay.delaunay2d(pts)
        if res is not None:
            return res
        tri = SciPyDelaunay(np.asarray(pts))
        return {
            "simplices": tri.simplices,
            "convex_hull": tri.convex_hull,
        }
