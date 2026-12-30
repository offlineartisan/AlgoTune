from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_mvee_ext",
    sources=["_mvee_ext.cpp"],
    include_dirs=[np.get_include(), "/usr/include/openblas"],
    libraries=["openblas"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-exceptions"],
)

setup(name="_mvee_ext", ext_modules=[ext])
