from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_kde_ext",
    sources=["_kde_ext.cpp"],
    include_dirs=[np.get_include()],
    libraries=["openblas", "m"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fopenmp"],
    extra_link_args=["-fopenmp"],
)

setup(name="_kde_ext", ext_modules=[ext])
