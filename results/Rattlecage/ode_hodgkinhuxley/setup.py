from setuptools import setup, Extension

ext = Extension(
    "_hh_ext",
    sources=["_hh_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-plt"],
)

setup(
    name="_hh_ext",
    ext_modules=[ext],
)
