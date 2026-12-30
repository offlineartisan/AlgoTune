from setuptools import setup, Extension

ext = Extension(
    "_cvar_ext",
    sources=["_cvar_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-ffast-math", "-fno-finite-math-only", "-fno-plt"],
)

setup(
    name="_cvar_ext",
    ext_modules=[ext],
)
