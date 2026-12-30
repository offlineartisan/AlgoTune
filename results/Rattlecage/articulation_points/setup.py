from setuptools import setup, Extension

ext = Extension(
    "_ap_ext",
    sources=["_ap_ext.c"],
    extra_compile_args=["-O3", "-march=native", "-fno-plt"],
)

setup(
    name="_ap_ext",
    ext_modules=[ext],
)
