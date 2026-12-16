import pathlib
import subprocess
import sys

cmake, source, build, stamp = sys.argv[1:]
if not (pathlib.Path(build) / "build.ninja").exists():
    subprocess.run([cmake, "-S", source, "-B", build, "-G", "Ninja",
                    "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=OFF"], check=True)
subprocess.run([cmake, "--build", build, "--target", "denox"], check=True)
pathlib.Path(stamp).touch()
