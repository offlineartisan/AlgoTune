from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_fcd_ext",
    sources=["_fcd_ext.cpp"],
    include_dirs=[np.get_include()],
    libraries=["openblas", "m"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_fcd_ext", ext_modules=[ext])
