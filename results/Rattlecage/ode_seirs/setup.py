from setuptools import setup, Extension

ext = Extension(
    "_ode_seirs_ext",
    sources=["_ode_seirs_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-exceptions", "-fno-math-errno"],
)

setup(name="_ode_seirs_ext", ext_modules=[ext])
