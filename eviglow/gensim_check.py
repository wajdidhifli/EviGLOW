"""Numerical preflight for Gensim's native BLAS wrapper (upstream issue #3665)."""

from __future__ import annotations

import ctypes as ct
from functools import lru_cache
import hashlib
from pathlib import Path
from typing import Any


def _probe() -> dict[str, Any]:
    # Read an exported Cython function capsule; do not change library pointers.
    import gensim
    from gensim.models import word2vec_inner as inner

    name = {0: "our_dot_double", 1: "our_dot_float", 2: "our_dot_noblas"}.get(inner.FAST_VERSION)
    if name is None or name not in inner.__pyx_capi__:
        raise RuntimeError("Unsupported Gensim BLAS interface: cannot verify numerical correctness")
    get_name = ct.pythonapi.PyCapsule_GetName
    get_name.argtypes, get_name.restype = [ct.py_object], ct.c_char_p
    get_ptr = ct.pythonapi.PyCapsule_GetPointer
    get_ptr.argtypes, get_ptr.restype = [ct.py_object, ct.c_char_p], ct.c_void_p
    capsule = inner.__pyx_capi__[name]
    address = get_ptr(capsule, get_name(capsule))
    I, F = ct.POINTER(ct.c_int), ct.POINTER(ct.c_float)
    dot = ct.CFUNCTYPE(ct.c_float, I, F, I, F, I)(address)
    cases = []
    for width in (1, 4):
        n, stride = ct.c_int(width), ct.c_int(1)
        x = (ct.c_float * width)(1., *([0.] * (width - 1)))
        for expected in (-2., -1., -.5, 0., .5, 1., 2.):
            y = (ct.c_float * width)(expected, *([0.] * (width - 1)))
            actual = float(dot(ct.byref(n), x, ct.byref(stride), y, ct.byref(stride)))
            cases.append({"width": width, "expected": expected, "actual": actual})
    binary = Path(inner.__file__)
    return {
        "gensim_version": gensim.__version__, "binary_path": str(binary),
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "fast_version": int(inner.FAST_VERSION), "wrapper": name, "cases": cases,
    }


@lru_cache(maxsize=1)
def assert_word2vec_backend() -> dict[str, Any]:
    result = _probe()
    failed = [c for c in result["cases"] if c["actual"] != c["expected"]]
    if failed:
        raise RuntimeError(
            "Gensim numerical preflight FAILED: " + repr(failed) + ". "
            "This binary can replace dot(-1) with 0 (upstream Gensim issue #3665; "
            "a fix is proposed in https://github.com/piskvorky/gensim/pull/3668). "
            "Do not train or reuse its warm starts. Install a Gensim build containing PR #3668, "
            "or run scripts/build_gensim_fix.py from https://github.com/wajdidhifli/EviGLOW "
            "and prefix commands with `PYTHONPATH=.deps/gensim_sdotfix:.` (see README.md)."
        )
    return result


if __name__ == "__main__":
    import json
    print(json.dumps(assert_word2vec_backend(), indent=2))
