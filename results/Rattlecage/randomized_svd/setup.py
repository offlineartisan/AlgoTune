from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_rsvd_ext",
    sources=["_rsvd_ext.cpp"],
    include_dirs=[np.get_include()],
    libraries=["openblas", "m"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fopenmp"],
    extra_link_args=["-fopenmp"],
)

setup(name="_rsvd_ext", ext_modules=[ext])
