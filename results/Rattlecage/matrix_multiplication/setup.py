from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_matmul_ext",
    sources=["_matmul_ext.cpp"],
    include_dirs=[np.get_include(), "/usr/include/openblas"],
    libraries=["openblas"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-exceptions"],
)

setup(name="_matmul_ext", ext_modules=[ext])
