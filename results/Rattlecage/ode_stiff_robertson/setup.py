from setuptools import setup, Extension

ext = Extension(
    "_robertson_ext",
    sources=["_robertson_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_robertson_ext", ext_modules=[ext])
