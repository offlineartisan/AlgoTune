from setuptools import setup, Extension

ext = Extension(
    "_gzip_ext",
    sources=["_gzip_ext.c"],
    extra_compile_args=["-O3", "-march=native"],
    libraries=["deflate"],
)

setup(name="_gzip_ext", ext_modules=[ext])
