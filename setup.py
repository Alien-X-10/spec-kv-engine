from __future__ import annotations

import os
import sys
from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import find_packages, setup


class SpecKVBuildExt(build_ext):
    """Custom build_ext supporting GCC/Clang (-std=c++20 -O3) and MSVC."""

    def build_extensions(self) -> None:
        compiler_type = getattr(self.compiler, "compiler_type", "")
        for ext in self.extensions:
            if compiler_type == "msvc":
                ext.extra_compile_args = [
                    "/std:c++20",
                    "/O2",
                    "/W4",
                    "/EHsc",
                ]
            else:
                ext.extra_compile_args = [
                    "-std=c++20",
                    "-O3",
                    "-Wall",
                    "-Wextra",
                    "-Wpedantic",
                ]
                if sys.platform == "darwin":
                    ext.extra_compile_args.append("-stdlib=libc++")
        super().build_extensions()


ROOT = Path(__file__).resolve().parent
CSRC_DIR = os.path.relpath(ROOT / "csrc", ROOT)

ext_modules = [
    Pybind11Extension(
        "_spec_kv_cpp",
        sources=[os.path.join(CSRC_DIR, "bindings.cpp")],
        include_dirs=[CSRC_DIR],
        cxx_std=20,
        extra_compile_args=["-std=c++20", "-O3"],
    ),
]

setup(
    name="spec-kv-engine",
    version="0.1.0",
    packages=find_packages(include=["spec_kv", "spec_kv.*"]),
    ext_modules=ext_modules,
    cmdclass={"build_ext": SpecKVBuildExt},
    zip_safe=False,
)
