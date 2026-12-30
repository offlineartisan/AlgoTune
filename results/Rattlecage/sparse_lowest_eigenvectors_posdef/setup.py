from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy as np

ext = Extension(
    "_speig_ext",
    sources=["_speig_ext.pyx"],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-march=native", "-ffast-math", "-fno-finite-math-only", "-fno-plt"],
)

setup(
    name="_speig_ext",
    ext_modules=cythonize([ext], language_level="3"),
)
