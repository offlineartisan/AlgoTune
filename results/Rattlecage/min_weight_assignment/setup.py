from setuptools import setup, Extension

ext = Extension(
    "_min_weight_assignment_ext",
    sources=["_min_weight_assignment_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-trapping-math", "-fno-math-errno"],
)

setup(name="_min_weight_assignment_ext", ext_modules=[ext])
