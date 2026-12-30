from setuptools import setup, Extension

ext = Extension(
    "_cis_fast",
    sources=["_cis_fast.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_cis_fast", ext_modules=[ext])
