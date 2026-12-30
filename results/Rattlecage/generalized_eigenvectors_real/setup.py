from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_geigh_real",
    sources=["_geigh_real.cpp"],
    include_dirs=[np.get_include(), "/usr/include/openblas"],
    libraries=["openblas"],
    language="c++",
    extra_compile_args=["-O3", "-march=native", "-std=c++20", "-fno-math-errno", "-fno-trapping-math"],
)

setup(name="_geigh_real", ext_modules=[ext])
