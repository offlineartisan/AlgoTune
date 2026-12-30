from setuptools import setup, Extension

ext = Extension(
    "_pde_burgers1d_ext",
    sources=["_pde_burgers1d_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-trapping-math", "-fno-math-errno"],
)

setup(name="_pde_burgers1d_ext", ext_modules=[ext])
