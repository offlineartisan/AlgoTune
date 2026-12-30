from setuptools import setup, Extension

ext = Extension(
    "_btsp",
    sources=["_btsp.cpp"],
    language="c++",
    extra_compile_args=["-O3", "-march=native", "-std=c++20", "-fno-math-errno"],
)

setup(name="_btsp", ext_modules=[ext])
