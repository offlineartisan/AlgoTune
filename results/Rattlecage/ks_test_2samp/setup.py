from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_ks2samp_ext",
    sources=["_ks2samp_ext.c"],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-march=native"],
)

setup(
    name="_ks2samp_ext",
    ext_modules=[ext],
)
