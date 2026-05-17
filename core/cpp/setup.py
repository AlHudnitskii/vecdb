from setuptools import setup, Extension
import pybind11

ext = Extension(
    "distance_cpp",
    sources=["distance.cpp"],
    include_dirs=[pybind11.get_include()],
    language="c++",
    extra_compile_args=["/O2", "/std:c++17", "/arch:AVX2", "/fp:fast"],
)

setup(name="distance_cpp", ext_modules=[ext])
