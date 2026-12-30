from setuptools import setup, Extension

ext = Extension(
    "_heat1d",
    sources=["_heat1d.cpp"],
    language="c++",
    extra_compile_args=["-O3", "-march=native", "-std=c++20", "-fno-math-errno", "-fno-trapping-math"],
)

setup(name="_heat1d", ext_modules=[ext])
