from setuptools import setup, Extension

ext = Extension(
    "_aesgcm_ext",
    sources=["_aesgcm_ext.c"],
    libraries=["crypto"],
    extra_compile_args=["-O3", "-march=native"],
)

setup(
    name="_aesgcm_ext",
    ext_modules=[ext],
)
