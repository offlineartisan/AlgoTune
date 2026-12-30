from setuptools import setup, Extension

ext = Extension(
    "_ccap_ext",
    sources=["_ccap_ext.cpp"],
    include_dirs=["/usr/include/openblas"],
    libraries=["openblas"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_ccap_ext", ext_modules=[ext])
