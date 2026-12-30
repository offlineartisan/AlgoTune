from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_simplex_fast",
    sources=["_simplex_fast.cpp"],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_simplex_fast", ext_modules=[ext])
