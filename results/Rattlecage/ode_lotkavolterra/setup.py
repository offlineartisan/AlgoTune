from setuptools import setup, Extension

ext = Extension(
    "_ode_lotkavolterra_ext",
    sources=["_ode_lotkavolterra_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-trapping-math", "-fno-math-errno"],
)

setup(name="_ode_lotkavolterra_ext", ext_modules=[ext])
