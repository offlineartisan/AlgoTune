from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_kdtree_ext",
    sources=["_kdtree_ext.cpp"],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-exceptions"],
)

setup(name="_kdtree_ext", ext_modules=[ext])
