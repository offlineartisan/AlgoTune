from setuptools import setup, Extension

ext = Extension(
    "_kalman_filter_ext",
    sources=["_kalman_filter_ext.cpp"],
    libraries=["openblas", "lapacke"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-trapping-math", "-fno-math-errno"],
)

setup(name="_kalman_filter_ext", ext_modules=[ext])
