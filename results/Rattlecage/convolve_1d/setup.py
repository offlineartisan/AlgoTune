from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_conv1d",
    sources=["_conv1d.cpp"],
    include_dirs=[np.get_include()],
    libraries=["fftw3", "fftw3f"],
    language="c++",
    extra_compile_args=["-O3", "-march=native", "-std=c++20", "-fno-math-errno", "-fno-trapping-math"],
)

setup(name="_conv1d", ext_modules=[ext])
