from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy as np

ext = Extension(
    "_qr_fast",
    sources=["_qr_fast.pyx"],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-march=native"],
)

setup(name="_qr_fast", ext_modules=cythonize([ext], compiler_directives={"language_level": 3}))
