from setuptools import setup, Extension
from Cython.Build import cythonize

ext = Extension(
    "_comm_ext",
    sources=["_comm_ext.pyx"],
    extra_compile_args=["-O3", "-march=native", "-fno-plt"],
)

setup(
    name="_comm_ext",
    ext_modules=cythonize([ext], language_level="3"),
)
