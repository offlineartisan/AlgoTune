from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_rotate2d_fast",
    sources=["_rotate2d_fast.cpp"],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_rotate2d_fast", ext_modules=[ext])
