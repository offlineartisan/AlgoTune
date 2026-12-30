from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_fast_glasso_csc",
    sources=["_fast_glasso_csc.c"],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-march=native"],
)
setup(name="_fast_glasso_csc", ext_modules=[ext])
