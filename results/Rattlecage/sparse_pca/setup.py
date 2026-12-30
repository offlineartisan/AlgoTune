from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy as np

ext = Extension(
    "_spca_fast",
    sources=["_spca_fast.pyx"],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-march=native"],
)

setup(name="_spca_fast", ext_modules=cythonize([ext], compiler_directives={"language_level": 3}))
