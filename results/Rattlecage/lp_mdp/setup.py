from setuptools import setup, Extension

ext = Extension(
    "_mdp_ext",
    sources=["_mdp_ext.cpp"],
    libraries=["openblas", "m"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17"],
)

setup(name="_mdp_ext", ext_modules=[ext])
