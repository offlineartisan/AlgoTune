from setuptools import setup, Extension

ext = Extension(
    "_zeta_ext",
    sources=["_zeta_ext.c"],
    libraries=["m"],
    extra_compile_args=["-O3", "-march=native", "-fno-math-errno"],
)

setup(
    name="_zeta_ext",
    ext_modules=[ext],
)
