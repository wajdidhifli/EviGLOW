"""Build a project-local Gensim overlay with the two-line upstream BLAS fix.

No downloads, pip installation, or writes to the global Python environment.
Requires the already installed NumPy, Cython, setuptools, and a local C compiler.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil

import gensim
import numpy as np
from Cython.Build import cythonize
from setuptools import Extension, setup


ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / ".deps" / "gensim_sdotfix"
MODULES = ("word2vec_inner", "doc2vec_inner", "fasttext_inner")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    source = Path(gensim.__file__).resolve().parent
    if gensim.__version__ != "4.4.0":
        raise RuntimeError("This reviewed local repair is restricted to Gensim 4.4.0")
    marker = TARGET / "repair_manifest.json"
    if marker.exists():
        info = json.loads(marker.read_text())
        if all((TARGET / p).exists() and sha(TARGET / p) == h for p, h in info["patched_files_sha256"].items()):
            print(f"Verified existing local repair: {TARGET}")
            return
        raise RuntimeError("Existing repair checksum mismatch; preserve it for inspection")
    TARGET.mkdir(parents=True, exist_ok=True)
    package = TARGET / "gensim"
    if not package.exists():
        shutil.copytree(source, package, ignore=shutil.ignore_patterns("__pycache__", "test_data"))
    pxd = package / "models" / "word2vec_inner.pxd"
    text = pxd.read_text()
    edits = []
    for name in ("sdot_ptr", "dsdot_ptr"):
        lines = text.splitlines(keepends=True)
        indexes = [i for i, line in enumerate(lines) if f"(*{name})" in line]
        if len(indexes) != 1:
            raise RuntimeError(f"Unexpected source declaration for {name}")
        i = indexes[0]
        before = lines[i]
        if "except -1 nogil" in before:
            lines[i] = before.replace("except -1 nogil", "noexcept nogil")
        elif "noexcept nogil" not in before:
            raise RuntimeError(f"Unexpected exception specification for {name}")
        edits.append({"name": name, "after": lines[i].strip()})
        text = "".join(lines)
    pxd.write_text(text)
    os.chdir(TARGET)
    extensions = [Extension(f"gensim.models.{name}", [f"gensim/models/{name}.pyx"],
                            include_dirs=[np.get_include(), str(package / "models")]) for name in MODULES]
    setup(
        name="eviglow-local-gensim-blas-fix", version="1.0",
        ext_modules=cythonize(extensions, include_path=[str(TARGET)], force=True,
                              compiler_directives={"language_level": 3}),
        script_args=["build_ext", "--inplace", "--build-temp", str(TARGET / "build_temp")],
    )
    files = {"gensim/models/word2vec_inner.pxd": sha(pxd)}
    for name in MODULES:
        matches = list((package / "models").glob(f"{name}*.so"))
        if len(matches) != 1:
            raise RuntimeError(f"Could not identify rebuilt binary for {name}")
        files[str(matches[0].relative_to(TARGET))] = sha(matches[0])
    info = {
        "base_version": gensim.__version__, "original_package_path": str(source),
        "upstream_issue": "https://github.com/piskvorky/gensim/issues/3665",
        "upstream_fix": "https://github.com/piskvorky/gensim/pull/3668",
        "edits": edits, "patched_files_sha256": files,
        "global_environment_modified": False,
    }
    marker.write_text(json.dumps(info, indent=2))
    print(f"Built isolated repair: {TARGET}. Validate using: PYTHONPATH=.deps/gensim_sdotfix:. python -m eviglow.gensim_check")


if __name__ == "__main__":
    main()
