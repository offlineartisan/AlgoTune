from setuptools import setup, Extension

ext = Extension(
    "_chacha_ext",
    sources=["_chacha_ext.c"],
    libraries=["crypto"],
    extra_compile_args=["-O3", "-march=native", "-fopenmp"],
    extra_link_args=["-fopenmp"],
)

setup(name="_chacha_ext", ext_modules=[ext])
