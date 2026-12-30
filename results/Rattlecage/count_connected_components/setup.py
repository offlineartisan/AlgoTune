from setuptools import setup, Extension

ext = Extension(
    "_cc_ext",
    sources=["_cc_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_cc_ext", ext_modules=[ext])
