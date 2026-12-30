from setuptools import setup, Extension

ext = Extension(
    "_stable_matching",
    sources=["_stable_matching.cpp"],
    language="c++",
    extra_compile_args=["-O3", "-march=native", "-std=c++20"],
)

setup(name="_stable_matching", ext_modules=[ext])
