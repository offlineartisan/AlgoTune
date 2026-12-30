from setuptools import setup, Extension

ext = Extension(
    "_eff_ext",
    sources=["_eff_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_eff_ext", ext_modules=[ext])
