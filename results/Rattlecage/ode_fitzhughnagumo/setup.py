from setuptools import setup, Extension

ext = Extension(
    "_fast_fhn",
    sources=["_fast_fhn.c"],
    extra_compile_args=["-O3", "-march=native", "-fno-math-errno"],
)
setup(name="_fast_fhn", ext_modules=[ext])
