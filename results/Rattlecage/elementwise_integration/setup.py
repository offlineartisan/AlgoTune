from setuptools import setup, Extension

ext = Extension(
    "_ew_int_ext",
    sources=["_ew_int_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-exceptions", "-fno-math-errno"],
)

setup(name="_ew_int_ext", ext_modules=[ext])
