from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_fast_wasserstein",
    sources=["_fast_wasserstein.c"],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-march=native", "-fno-math-errno"],
)
setup(name="_fast_wasserstein", ext_modules=[ext])
