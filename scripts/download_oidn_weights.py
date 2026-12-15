#!/usr/bin/env python3
"""Downloads the weights of Open Image Denoise (Apache-2.0) into a directory."""

import argparse
import hashlib
import urllib.request
from pathlib import Path

COMMIT = "28883d1769d5930e13cf7f1676dd852bd81ed9e7"
URL = f"https://media.githubusercontent.com/media/RenderKit/oidn-weights/{COMMIT}/"
LICENSE_URL = (
    f"https://raw.githubusercontent.com/RenderKit/oidn-weights/{COMMIT}/LICENSE.txt"
)
SHA256 = {
    "rt_hdr_calb_cnrm_small.tza": "a6c43bfdbff01bdd8a9c777e139720f9e58b872a50c8db07079bddd007482dc5",
    "rt_hdr_calb_cnrm.tza": "d0057057bd76c64e3e67b449728ef8f4fd2f11ccfb74c1e59b9d50dafd50ee0e",
    "LICENSE.txt": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    directory.mkdir(parents=True, exist_ok=True)

    for name, sha256 in SHA256.items():
        path = directory / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
            continue
        url = LICENSE_URL if name == "LICENSE.txt" else URL + name
        print(f"downloading {url}")
        with urllib.request.urlopen(url, timeout=60) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != sha256:
            raise SystemExit(f"{url}: unexpected checksum")
        partial = path.with_suffix(".part")
        partial.write_bytes(content)
        partial.replace(path)


if __name__ == "__main__":
    main()
