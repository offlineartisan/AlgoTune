import scipy.ndimage
import _fast_affine


class Solver:
    def solve(self, problem):
        image = problem["image"]
        matrix = problem["matrix"]
        res = _fast_affine.affine_transform_2d(image, matrix)
        if res is not None:
            return {"transformed_image": res}
        try:
            out = scipy.ndimage.affine_transform(image, matrix, order=3, mode="constant")
            return {"transformed_image": out}
        except Exception:
            return {"transformed_image": []}
