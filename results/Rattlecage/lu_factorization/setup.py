from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_fast_lu",
    sources=["_fast_lu.c"],
    include_dirs=[np.get_include()],
    libraries=["openblas"],
    extra_compile_args=["-O3", "-march=native"],
)
setup(name="_fast_lu", ext_modules=[ext])
