import numpy as np
from setuptools import setup, Extension

ext = Extension(
    "_queens_with_obstacles_ext",
    sources=["_queens_with_obstacles_ext.cpp"],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_queens_with_obstacles_ext", ext_modules=[ext])
