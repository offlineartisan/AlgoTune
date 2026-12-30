from setuptools import setup, Extension

ext = Extension(
    "_kcenters",
    sources=["_kcenters.cpp"],
    language="c++",
    extra_compile_args=["-O3", "-march=native", "-std=c++20", "-fno-math-errno"],
)

setup(name="_kcenters", ext_modules=[ext])
