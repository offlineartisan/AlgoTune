from setuptools import setup, Extension

ext = Extension(
    "_factor_ext",
    sources=["_factor_ext.cpp"],
    libraries=["gmp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-plt"],
)

setup(
    name="_factor_ext",
    ext_modules=[ext],
)
