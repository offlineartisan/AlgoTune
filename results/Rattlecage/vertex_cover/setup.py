from setuptools import setup, Extension

ext = Extension(
    "_vc_ext",
    sources=["_vc_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_vc_ext", ext_modules=[ext])
