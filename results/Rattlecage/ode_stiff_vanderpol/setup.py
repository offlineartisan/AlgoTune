from setuptools import setup, Extension

ext = Extension(
    "_vdp_ext",
    sources=["_vdp_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_vdp_ext", ext_modules=[ext])
