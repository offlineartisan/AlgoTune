import numpy as np
from setuptools import setup, Extension

ext = Extension(
    "_lqr_ext",
    sources=["_lqr_ext.cpp"],
    include_dirs=[np.get_include(), "/usr/include/openblas"],
    libraries=["openblas"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_lqr_ext", ext_modules=[ext])
