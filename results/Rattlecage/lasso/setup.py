from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy as np

ext = Extension(
    "_lasso_ext",
    sources=["_lasso_ext.pyx"],
    include_dirs=[np.get_include(), "."],
    language="c++",
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-ffast-math", "-fno-finite-math-only", "-fno-plt"],
)

setup(
    name="_lasso_ext",
    ext_modules=cythonize([ext], language_level="3"),
)
