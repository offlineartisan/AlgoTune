from setuptools import setup, Extension

ext = Extension(
    "_wing_ext",
    sources=["_wing_ext.c"],
    extra_compile_args=["-O3", "-march=native", "-fno-math-errno"],
    libraries=["m"],
)

setup(name="_wing_ext", ext_modules=[ext])
