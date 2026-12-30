from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_lsq_fast",
    sources=["_lsq_fast.cpp"],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_lsq_fast", ext_modules=[ext])
