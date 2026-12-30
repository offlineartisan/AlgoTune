from setuptools import setup, Extension

ext = Extension(
    "_mdkp_ext",
    sources=["_mdkp_ext.cpp"],
    libraries=["m"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_mdkp_ext", ext_modules=[ext])
