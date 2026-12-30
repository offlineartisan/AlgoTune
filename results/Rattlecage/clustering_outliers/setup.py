from setuptools import setup, Extension

ext = Extension(
    "_hdb_ext",
    sources=["_hdb_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-math-errno"],
    libraries=["openblas", "m"],
)

setup(name="_hdb_ext", ext_modules=[ext])
