from setuptools import setup, Extension

ext = Extension(
    "_lp_box",
    sources=["_lp_box.cpp"],
    language="c++",
    extra_compile_args=["-O3", "-march=native", "-std=c++20", "-fno-math-errno", "-fno-trapping-math"],
)

setup(name="_lp_box", ext_modules=[ext])
