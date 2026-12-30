from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_laplacian_ext",
    sources=["_laplacian_ext.c"],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-march=native", "-fno-math-errno"],
)

setup(
    name="_laplacian_ext",
    ext_modules=[ext],
)
