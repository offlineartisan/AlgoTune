import numpy as np
from setuptools import setup, Extension

ext = Extension(
    "_rbf_ext",
    sources=["_rbf_ext.cpp"],
    include_dirs=[np.get_include(), "/usr/include/openblas"],
    libraries=["openblas"],
    extra_compile_args=["-O3", "-march=native", "-fno-wrapv", "-fomit-frame-pointer", "-fno-stack-protector", "-fno-stack-clash-protection", "-std=c++17"],
)

setup(name="_rbf_ext", ext_modules=[ext])
