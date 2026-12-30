from setuptools import setup, Extension

ext = Extension(
    "_dijkstra_ext",
    sources=["_dijkstra_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-exceptions"],
)

setup(name="_dijkstra_ext", ext_modules=[ext])
