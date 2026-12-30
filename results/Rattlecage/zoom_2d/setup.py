from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_zoom_ext",
    sources=["_zoom_ext.cpp"],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-plt", "-ffast-math", "-fno-finite-math-only"],
)

setup(
    name="_zoom_ext",
    ext_modules=[ext],
)
