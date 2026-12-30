from setuptools import setup, Extension

ext = Extension(
    "_markowitz_ext",
    sources=["_markowitz_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-plt"],
)

setup(
    name="_markowitz_ext",
    ext_modules=[ext],
)
