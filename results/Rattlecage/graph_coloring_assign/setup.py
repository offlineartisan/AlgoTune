from setuptools import setup, Extension

ext = Extension(
    "_gc_ext",
    sources=["_gc_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-exceptions"],
)

setup(name="_gc_ext", ext_modules=[ext])
