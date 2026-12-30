from setuptools import setup, Extension

ext = Extension(
    "_ee_ext",
    sources=["_ee_ext.c"],
    extra_compile_args=["-O3", "-march=native"],
)

setup(name="_ee_ext", ext_modules=[ext])
