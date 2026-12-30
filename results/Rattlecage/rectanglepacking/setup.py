from setuptools import setup, Extension

ext = Extension(
    "_rectpack_ext",
    sources=["_rectpack_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(
    name="_rectpack_ext",
    ext_modules=[ext],
)
