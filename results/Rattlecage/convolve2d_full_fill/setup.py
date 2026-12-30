import numpy as np
from setuptools import setup, Extension

ext = Extension(
    "_convolve2d_full_fill_ext",
    sources=["_convolve2d_full_fill_ext.cpp"],
    include_dirs=[np.get_include()],
    libraries=["fftw3"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-trapping-math", "-fno-math-errno"],
)

setup(name="_convolve2d_full_fill_ext", ext_modules=[ext])
