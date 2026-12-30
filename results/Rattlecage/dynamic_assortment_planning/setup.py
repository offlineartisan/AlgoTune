from setuptools import setup, Extension

ext = Extension(
    "_dap_ext",
    sources=["_dap_ext.c"],
    extra_compile_args=["-O3", "-march=native"],
)

setup(
    name="_dap_ext",
    ext_modules=[ext],
)
