import numpy as np
from setuptools import setup, Extension

ext = Extension(
    "_spectral_clustering_ext",
    sources=["_spectral_clustering_ext.cpp"],
    include_dirs=[np.get_include()],
    libraries=["openblas", "lapacke"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-trapping-math", "-fno-math-errno"],
)

setup(name="_spectral_clustering_ext", ext_modules=[ext])
