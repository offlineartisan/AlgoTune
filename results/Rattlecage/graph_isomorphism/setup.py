from setuptools import setup, Extension

ext = Extension(
    "_iso_ext",
    sources=["_iso_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_iso_ext", ext_modules=[ext])
