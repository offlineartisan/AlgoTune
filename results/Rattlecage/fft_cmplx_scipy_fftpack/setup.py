import numpy as np
from setuptools import setup, Extension

ext = Extension(
    "_fft2_ext",
    sources=["_fft2_ext.cpp"],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-march=native", "-ffast-math", "-fno-wrapv", "-fomit-frame-pointer", "-fno-stack-protector", "-fno-stack-clash-protection", "-std=c++17"],
)

setup(name="_fft2_ext", ext_modules=[ext])
