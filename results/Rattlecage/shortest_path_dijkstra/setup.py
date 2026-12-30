from setuptools import setup, Extension

ext = Extension(
    "_dijkstra_ext",
    sources=["_dijkstra_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-fno-wrapv", "-fomit-frame-pointer", "-fno-stack-protector", "-fno-stack-clash-protection", "-std=c++17"],
)

setup(name="_dijkstra_ext", ext_modules=[ext])
