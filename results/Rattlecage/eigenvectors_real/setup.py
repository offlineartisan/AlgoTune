from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_eigh_real",
    sources=["_eigh_real.cpp"],
    include_dirs=[np.get_include(), "/usr/include/openblas"],
    libraries=["openblas"],
    language="c++",
    extra_compile_args=["-O3", "-march=native", "-std=c++20", "-fno-math-errno", "-fno-trapping-math"],
)

setup(name="_eigh_real", ext_modules=[ext])
