from setuptools import setup, Extension

ext = Extension(
    "_b64_fast",
    sources=["_b64_fast.c"],
    extra_compile_args=["-O3", "-march=native", "-funroll-loops"],
)

setup(name="_b64_fast", ext_modules=[ext])
