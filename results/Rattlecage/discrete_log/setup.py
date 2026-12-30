from setuptools import setup, Extension

ext = Extension(
    "_dlog_ext",
    sources=["_dlog_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_dlog_ext", ext_modules=[ext])
