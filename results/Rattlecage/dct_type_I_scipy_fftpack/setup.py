import numpy as np
from setuptools import setup, Extension

ext = Extension(
    "_dct_type_I_ext",
    sources=["_dct_type_I_ext.cpp"],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-trapping-math", "-fno-math-errno"],
)

setup(name="_dct_type_I_ext", ext_modules=[ext])
