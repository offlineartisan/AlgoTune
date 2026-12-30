import numpy as np
from setuptools import setup, Extension

ext = Extension(
    "_matrix_exponential_ext",
    sources=["_matrix_exponential_ext.cpp"],
    include_dirs=[np.get_include()],
    libraries=["openblas", "lapacke"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-trapping-math", "-fno-math-errno"],
)

setup(name="_matrix_exponential_ext", ext_modules=[ext])
