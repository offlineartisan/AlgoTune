from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_sinkhorn_ext",
    sources=["_sinkhorn_ext.c"],
    include_dirs=[np.get_include()],
    libraries=["m"],
    extra_compile_args=["-O3", "-march=native", "-fno-math-errno"],
)

setup(
    name="_sinkhorn_ext",
    ext_modules=[ext],
)
