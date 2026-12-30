from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_lorenz96_fast",
    sources=["_lorenz96_fast.cpp"],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_lorenz96_fast", ext_modules=[ext])
