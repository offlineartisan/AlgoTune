from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_l1_ext",
    sources=["_l1_ext.cpp"],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-math-errno"],
    libraries=["m"],
)

setup(name="_l1_ext", ext_modules=[ext])
