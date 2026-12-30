import numpy as np
from setuptools import setup, Extension

ext = Extension(
    "_linear_system_solver_ext",
    sources=["_linear_system_solver_ext.cpp"],
    include_dirs=[np.get_include()],
    libraries=["openblas", "lapacke"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-trapping-math", "-fno-math-errno"],
)

setup(name="_linear_system_solver_ext", ext_modules=[ext])
