from setuptools import setup, Extension

ext = Extension(
    "_mwis_ext",
    sources=["_mwis_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-plt"],
)

setup(
    name="_mwis_ext",
    ext_modules=[ext],
)
