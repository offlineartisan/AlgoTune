from setuptools import setup, Extension

ext = Extension(
    "_cfl_ext",
    sources=["_cfl_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-exceptions"],
)

setup(name="_cfl_ext", ext_modules=[ext])
