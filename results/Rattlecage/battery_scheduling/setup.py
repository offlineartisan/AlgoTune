from setuptools import setup, Extension

ext = Extension(
    "_battery_scheduling_ext",
    sources=["_battery_scheduling_ext.cpp"],
    extra_compile_args=["-O3", "-march=native", "-std=c++17", "-fno-trapping-math", "-fno-math-errno"],
)

setup(name="_battery_scheduling_ext", ext_modules=[ext])
