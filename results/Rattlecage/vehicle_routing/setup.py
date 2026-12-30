from setuptools import setup, Extension

ext = Extension(
    "_vrp_ext",
    sources=["_vrp_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_vrp_ext", ext_modules=[ext])
