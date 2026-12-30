from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_chebyshev_ext",
    sources=["_chebyshev_ext.c"],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-march=native", "-fno-math-errno"],
)

setup(
    name="_chebyshev_ext",
    ext_modules=[ext],
)
