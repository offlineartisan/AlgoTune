from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_fast_chol",
    sources=["_fast_chol.c"],
    include_dirs=[np.get_include()],
    libraries=["openblas"],
    extra_compile_args=["-O3", "-march=native"],
)
setup(name="_fast_chol", ext_modules=[ext])
