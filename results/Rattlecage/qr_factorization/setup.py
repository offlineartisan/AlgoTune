from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy as np

ext = Extension(
    "_qr_ext",
    sources=["_qr_ext.pyx"],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-march=native", "-fno-plt"],
)

setup(
    name="_qr_ext",
    ext_modules=cythonize([ext], language_level="3"),
)
