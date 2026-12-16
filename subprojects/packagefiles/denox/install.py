import os
import pathlib
import shutil
import sys

build, destination = map(pathlib.Path, sys.argv[1:])
if destination.is_absolute():
    destination = pathlib.Path(os.environ.get("DESTDIR", "/")) / destination.relative_to("/")
else:
    destination = pathlib.Path(os.environ["MESON_INSTALL_DESTDIR_PREFIX"]) / destination
# denox finds its shaders at ../share/denox relative to the executable
(destination / "bin").mkdir(parents=True, exist_ok=True)
shutil.copy2(build / "bin" / "denox", destination / "bin" / "denox")
shutil.copytree(build / "share" / "denox", destination / "share" / "denox", dirs_exist_ok=True)
