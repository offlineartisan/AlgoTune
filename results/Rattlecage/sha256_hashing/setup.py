from setuptools import setup, Extension

ext = Extension(
    "_sha256_ext",
    sources=["_sha256_ext.c"],
    extra_compile_args=["-O3", "-march=native", "-msha", "-mssse3", "-msse4.1"],
)

setup(name="_sha256_ext", ext_modules=[ext])
