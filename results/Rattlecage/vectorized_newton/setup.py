from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_vnewton_ext",
    sources=["_vnewton_ext.cpp"],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-exceptions"],
)

setup(name="_vnewton_ext", ext_modules=[ext])
