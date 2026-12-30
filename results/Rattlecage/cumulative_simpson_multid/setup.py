from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_csimp_ext",
    sources=["_csimp_ext.cpp"],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-math-errno"],
)

setup(name="_csimp_ext", ext_modules=[ext])
