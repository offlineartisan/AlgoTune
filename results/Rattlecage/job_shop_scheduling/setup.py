from setuptools import setup, Extension

ext = Extension(
    "_jssp_fast",
    sources=["_jssp_fast.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_jssp_fast", ext_modules=[ext])
