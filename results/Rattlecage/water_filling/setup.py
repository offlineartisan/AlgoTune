from setuptools import setup, Extension

ext = Extension(
    "_wf_ext",
    sources=["_wf_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-math-errno"],
    libraries=["m"],
)

setup(name="_wf_ext", ext_modules=[ext])
