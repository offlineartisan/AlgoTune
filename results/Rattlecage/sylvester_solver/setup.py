import numpy as np
from setuptools import setup, Extension

ext = Extension(
    "_sylv_ext",
    sources=["_sylv_ext.cpp"],
    include_dirs=[np.get_include(), "/usr/include/openblas"],
    libraries=["openblas"],
    extra_compile_args=["-O3", "-march=native", "-ffast-math", "-fno-wrapv", "-fomit-frame-pointer", "-fno-stack-protector", "-fno-stack-clash-protection", "-std=c++17"],
)

setup(name="_sylv_ext", ext_modules=[ext])
