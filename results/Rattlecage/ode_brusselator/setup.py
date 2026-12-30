from setuptools import setup, Extension

ext = Extension(
    "_brusselator_ext",
    sources=["_brusselator_ext.c"],
    libraries=["m"],
    extra_compile_args=["-O3", "-march=native", "-fno-math-errno"],
)

setup(
    name="_brusselator_ext",
    ext_modules=[ext],
)
