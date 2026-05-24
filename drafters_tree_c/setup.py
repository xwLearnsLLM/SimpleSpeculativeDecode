from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext
import pybind11

ext_modules = [
    Pybind11Extension(
        "TreeDrafterPybind",
        sources=[
            "TreeDrafterPybind.cpp",
        ],
        include_dirs=[
            ".",  # Directory contains TreeDrafter.h
            pybind11.get_include(),
        ],
    ),
]

setup(
    name="TreeDrafter",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
)
