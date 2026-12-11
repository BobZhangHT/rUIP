"""Build the optional scalar quadrature and recursion extension."""

import os
import shlex
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class BuildCore(build_ext):
    """Use the C11 and warning flags understood by the active compiler."""

    def build_extensions(self):
        if self.compiler.compiler_type == "msvc":
            flags = ["/std:c11", "/O2", "/W4"]
        else:
            flags = ["-std=c11", "-O3", "-Wall", "-Wextra"]
        for extension in self.extensions:
            extension.extra_compile_args = flags
        super().build_extensions()


driver = shlex.split(os.environ.get("CC", ""), posix=os.name != "nt")
cc = Path(driver[0].strip('"')).stem.lower() if driver else ""
options = {}
if os.name == "nt" and (cc == "gcc" or cc.endswith(("-gcc", "clang"))):
    options["build_ext"] = {"compiler": "mingw32"}

setup(
    ext_modules=[]
    if os.environ.get("RUIP_PURE_PYTHON") == "1"
    else [Extension("_ruip_core", ["core/recursion.c"], optional=True)],
    cmdclass={"build_ext": BuildCore},
    options=options,
)
