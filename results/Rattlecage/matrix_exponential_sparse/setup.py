from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_expm_sparse",
    sources=["_expm_sparse.cpp"],
    include_dirs=[np.get_include(), "/usr/include/openblas"],
    libraries=["openblas"],
    language="c++",
    extra_compile_args=["-O3", "-march=native", "-std=c++20", "-fno-math-errno"],
)

setup(name="_expm_sparse", ext_modules=[ext])
