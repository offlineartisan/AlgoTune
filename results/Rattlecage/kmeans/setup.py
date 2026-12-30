from setuptools import setup, Extension

ext = Extension(
    "_kmeans_ext",
    sources=["_kmeans_ext.cpp"],
    include_dirs=["/usr/include/openblas"],
    libraries=["openblas"],
    extra_compile_args=["-O3", "-march=native", "-ffast-math", "-fno-wrapv", "-fomit-frame-pointer", "-fno-stack-protector", "-fno-stack-clash-protection", "-std=c++17"],
)

setup(name="_kmeans_ext", ext_modules=[ext])
