from setuptools import setup, Extension

ext = Extension(
    "_mds_fast",
    sources=["_mds_fast.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_mds_fast", ext_modules=[ext])
