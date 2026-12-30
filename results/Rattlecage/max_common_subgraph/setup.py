from setuptools import setup, Extension

ext = Extension(
    "_mcs_ext",
    sources=["_mcs_ext.c"],
    extra_compile_args=["-O3", "-march=native"],
)

setup(
    name="_mcs_ext",
    ext_modules=[ext],
)
