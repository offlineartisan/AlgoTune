from setuptools import setup, Extension

ext = Extension(
    "_tsp_ext",
    sources=["_tsp_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_tsp_ext", ext_modules=[ext])
