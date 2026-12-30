from setuptools import setup, Extension

ext = Extension(
    "_nmf_ext",
    sources=["_nmf_ext.cpp"],
    include_dirs=["/usr/include/openblas"],
    libraries=["openblas"],
    extra_compile_args=["-O3", "-march=native", "-ffast-math", "-fno-wrapv", "-fomit-frame-pointer", "-fno-stack-protector", "-fno-stack-clash-protection", "-std=c++17"],
)

setup(name="_nmf_ext", ext_modules=[ext])
