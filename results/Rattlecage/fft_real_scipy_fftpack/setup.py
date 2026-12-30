from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_fast_fft",
    sources=["_fast_fft.cpp"],
    include_dirs=[np.get_include()],
    language="c++",
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-math-errno"],
)
setup(name="_fast_fft", ext_modules=[ext])
