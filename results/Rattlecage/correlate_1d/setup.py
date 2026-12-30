from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_corr1d_ext",
    sources=["_corr1d_ext.cpp"],
    include_dirs=[np.get_include()],
    libraries=["fftw3f", "m"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fopenmp"],
    extra_link_args=["-fopenmp"],
)

setup(name="_corr1d_ext", ext_modules=[ext])
