from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_eig_ext",
    sources=["_eig_ext.cpp"],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-math-errno"],
    libraries=["openblas", "m"],
)

setup(name="_eig_ext", ext_modules=[ext])
