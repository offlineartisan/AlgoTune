from setuptools import setup, Extension

ext = Extension(
    "_polyreal_ext",
    sources=["_polyreal_ext.cpp"],
    libraries=["dl", "m"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_polyreal_ext", ext_modules=[ext])
