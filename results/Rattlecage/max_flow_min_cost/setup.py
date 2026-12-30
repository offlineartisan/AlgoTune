from setuptools import setup, Extension

ext = Extension(
    "_fast_mcmf",
    sources=["_fast_mcmf.cpp"],
    language="c++",
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)
setup(name="_fast_mcmf", ext_modules=[ext])
