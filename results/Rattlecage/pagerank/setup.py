from setuptools import setup, Extension

ext = Extension(
    "_pr_ext",
    sources=["_pr_ext.c"],
    extra_compile_args=["-O3", "-march=native", "-fno-plt"],
)

setup(
    name="_pr_ext",
    ext_modules=[ext],
)
