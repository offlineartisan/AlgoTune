from setuptools import setup, Extension
import numpy as np

ext = Extension(
    "_lti_ext",
    sources=["_lti_ext.c"],
    include_dirs=[np.get_include()],
    libraries=["m"],
    extra_compile_args=["-O3", "-march=native", "-fno-math-errno"],
)

setup(
    name="_lti_ext",
    ext_modules=[ext],
)
