from setuptools import setup, Extension

ext = Extension(
    "_set_cover_ext",
    sources=["_set_cover_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_set_cover_ext", ext_modules=[ext])
