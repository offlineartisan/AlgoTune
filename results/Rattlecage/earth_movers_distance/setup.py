from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_fast_emd",
    sources=["_fast_emd.cpp"],
    include_dirs=[np.get_include()],
    language="c++",
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)
setup(name="_fast_emd", ext_modules=[ext])
