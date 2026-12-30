from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_svd_ext",
    sources=["_svd_ext.cpp"],
    include_dirs=[np.get_include(), "/usr/include/openblas"],
    libraries=["openblas"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-exceptions"],
)

setup(name="_svd_ext", ext_modules=[ext])
