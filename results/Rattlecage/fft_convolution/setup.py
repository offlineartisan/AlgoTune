from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_fftconv_ext",
    sources=["_fftconv_ext.c"],
    include_dirs=[np.get_include()],
    libraries=["fftw3"],
    extra_compile_args=["-O3", "-march=native", "-fno-math-errno"],
)

setup(
    name="_fftconv_ext",
    ext_modules=[ext],
)
