from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_queuing",
    sources=["_queuing.cpp"],
    include_dirs=[np.get_include()],
    language="c++",
    extra_compile_args=["-O3", "-march=native", "-std=c++20", "-fno-math-errno", "-fno-trapping-math"],
)

setup(name="_queuing", ext_modules=[ext])
