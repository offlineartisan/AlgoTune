from setuptools import setup, Extension

ext = Extension(
    "_mst",
    sources=["_mst.cpp"],
    language="c++",
    extra_compile_args=["-O3", "-march=native", "-std=c++20"],
)

setup(name="_mst", ext_modules=[ext])
