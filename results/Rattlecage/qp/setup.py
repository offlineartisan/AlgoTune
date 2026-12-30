from setuptools import setup, Extension

ext = Extension(
    "_qp_ext",
    sources=["_qp_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-math-errno"],
    libraries=["openblas", "m"],
)

setup(name="_qp_ext", ext_modules=[ext])
