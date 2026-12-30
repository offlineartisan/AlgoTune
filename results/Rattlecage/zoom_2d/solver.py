from typing import Any
import numpy as np
from _zoom_ext import zoom_2d_cubic


class Solver:
    def solve(self, problem: dict[str, Any], **kwargs) -> dict[str, Any]:
        image = problem["image"]
        zf = problem["zoom_factor"]
        arr = np.asarray(image, dtype=np.float64)
        if arr.ndim != 2 or arr.size == 0:
            import scipy.ndimage
            return {"zoomed_image": scipy.ndimage.zoom(image, zf, order=3, mode="constant")}
        in_h, in_w = arr.shape
        if isinstance(zf, (tuple, list)):
            zh, zw = float(zf[0]), float(zf[1])
        else:
            zh = zw = float(zf)
        out_h = int(round(in_h * zh))
        out_w = int(round(in_w * zw))
        if out_h <= 0 or out_w <= 0:
            return {"zoomed_image": np.empty((max(0, out_h), max(0, out_w)), dtype=np.float64)}
        return {"zoomed_image": zoom_2d_cubic(arr, out_h, out_w)}
