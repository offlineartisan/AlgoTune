from setuptools import setup, Extension

ext = Extension(
    "_mis_ext",
    sources=["_mis_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_mis_ext", ext_modules=[ext])
