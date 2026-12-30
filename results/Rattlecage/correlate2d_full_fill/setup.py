from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_corr2d_ext",
    sources=["_corr2d_ext.c"],
    include_dirs=[np.get_include()],
    libraries=["fftw3"],
    extra_compile_args=["-O3", "-march=native", "-ffast-math"],
)

setup(name="_corr2d_ext", ext_modules=[ext])
