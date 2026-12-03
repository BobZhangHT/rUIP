import os

from setuptools import Extension, setup

build_ext_options = {}
if os.name == "nt" and os.environ.get("CC", "").lower() in {"gcc", "mingw32-gcc"}:
    build_ext_options["compiler"] = "mingw32"


extensions = [Extension("ruip._core", ["core/recursion.c"])]
if os.environ.get("RUIP_PURE_PYTHON") == "1":
    extensions = []

setup(
    ext_modules=extensions,
    options={"build_ext": build_ext_options},
)
