from setuptools import setup, Extension

ext = Extension(
    "_setcover",
    sources=["_setcover.cpp"],
    language="c++",
    extra_compile_args=["-O3", "-march=native", "-std=c++20"],
)

setup(name="_setcover", ext_modules=[ext])
