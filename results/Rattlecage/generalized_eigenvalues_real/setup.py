from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy as np

ext = Extension(
    "_geig_fast",
    sources=["_geig_fast.pyx"],
    include_dirs=[np.get_include(), "."],
    language="c++",
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_geig_fast", ext_modules=cythonize([ext], compiler_directives={"language_level": 3}))
