from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_fast_psd",
    sources=["_fast_psd.c"],
    include_dirs=[np.get_include()],
    libraries=["openblas"],
    extra_compile_args=["-O3", "-march=native", "-fno-math-errno"],
)
setup(name="_fast_psd", ext_modules=[ext])
