from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_rocket_ext",
    sources=["_rocket_ext.cpp"],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-plt"],
)

setup(
    name="_rocket_ext",
    ext_modules=[ext],
)
