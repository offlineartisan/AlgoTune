from setuptools import setup, Extension

ext = Extension(
    "_mc_ext",
    sources=["_mc_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_mc_ext", ext_modules=[ext])
