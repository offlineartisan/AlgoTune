from setuptools import setup, Extension

ext = Extension(
    "_hires_ext",
    sources=["_hires_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-math-errno"],
    libraries=["m"],
)

setup(name="_hires_ext", ext_modules=[ext])
