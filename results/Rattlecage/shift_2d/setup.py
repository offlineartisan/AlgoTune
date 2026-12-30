from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_shift2d_ext",
    sources=["_shift2d_ext.cpp"],
    include_dirs=[np.get_include()],
    libraries=["m"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fopenmp"],
    extra_link_args=["-fopenmp"],
)

setup(name="_shift2d_ext", ext_modules=[ext])
