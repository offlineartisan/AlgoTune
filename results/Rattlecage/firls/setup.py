from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_firls_ext",
    sources=["_firls_ext.c"],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-march=native"],
)

setup(name="_firls_ext", ext_modules=[ext])
