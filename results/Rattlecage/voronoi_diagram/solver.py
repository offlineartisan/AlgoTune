from typing import Any
import numpy as np
from scipy.spatial import Voronoi as ScipyVoronoi
from _voronoi_ext import fast_voronoi


class Solver:
    def solve(self, problem: dict[str, Any]) -> dict[str, Any]:
        points = problem["points"]
        res = fast_voronoi(points)
        if res is not None:
            return res

        vor = ScipyVoronoi(points)
        regions = [list(r) for r in vor.regions]
        return {
            "vertices": vor.vertices,
            "regions": [regions[idx] for idx in vor.point_region],
            "point_region": np.arange(len(points)),
            "ridge_points": vor.ridge_points,
            "ridge_vertices": vor.ridge_vertices,
        }
