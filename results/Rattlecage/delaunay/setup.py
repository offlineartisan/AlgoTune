from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_delaunay",
    sources=["_delaunay.cpp"],
    include_dirs=[np.get_include()],
    language="c++",
    extra_compile_args=["-O3", "-march=native", "-std=c++20", "-fno-math-errno"],
)

setup(name="_delaunay", ext_modules=[ext])
