from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_matsqrt_ext",
    sources=["_matsqrt_ext.cpp"],
    include_dirs=[np.get_include()],
    libraries=["openblas", "m"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_matsqrt_ext", ext_modules=[ext])
