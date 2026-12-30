from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_outer_ext",
    sources=["_outer_ext.cpp"],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_outer_ext", ext_modules=[ext])
