from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_odr_ext",
    sources=["_odr_ext.c"],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-march=native", "-ffp-contract=off"],
)

setup(
    name="_odr_ext",
    ext_modules=[ext],
)
