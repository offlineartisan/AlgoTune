from setuptools import setup, Extension

ext = Extension(
    "_lyap_ext",
    sources=["_lyap_ext.c"],
    extra_compile_args=["-O3", "-march=native", "-fno-math-errno"],
    libraries=["openblas", "m"],
)

setup(name="_lyap_ext", ext_modules=[ext])
