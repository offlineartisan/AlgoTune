from setuptools import setup, Extension

ext = Extension(
    "_nbody",
    sources=["_nbody.cpp"],
    language="c++",
    extra_compile_args=["-O3", "-march=native", "-std=c++20", "-fno-math-errno", "-fno-trapping-math"],
)

setup(name="_nbody", ext_modules=[ext])
