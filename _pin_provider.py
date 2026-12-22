# Copyright 2026 Daniil Shmelev
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =========================================================================
"""scikit-build-core dynamic-metadata provider shared by pysiglib and pysiglib-cuda.

Reads ``__version__`` from ``pysiglib/_version.py`` (the single source of truth)
and emits:
- ``optional-dependencies`` for the base ``pysiglib`` wheel (``cuda``, ``jax``,
  and ``test`` extras), and
- ``dependencies`` for the ``pysiglib-cuda`` plugin wheel (``pysiglib==<version>``
  ABI-lockstep pin plus the CUDA 12 cuBLAS runtime).

PEP 621 forbids expressions in ``[project.dependencies]`` and
``[project.optional-dependencies]``, hence the build backend's
``[tool.scikit-build.metadata.*]`` indirection.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

# This file lives at the repo root next to pyproject.toml; pysiglib/_version.py
# is one level down.
_VERSION_FILE = Path(__file__).resolve().parent / "pysiglib" / "_version.py"


def _read_pysiglib_version() -> str:
    text = _VERSION_FILE.read_text(encoding="utf-8")
    match = re.search(r'^__version__\s*=\s*"(?P<v>[^"]+)"', text, re.MULTILINE)
    if match is None:
        raise RuntimeError(
            "Could not parse __version__ from " + str(_VERSION_FILE)
        )
    return match.group("v")


def dynamic_metadata(field: str, _settings: dict[str, Any] | None) -> Any:
    version = _read_pysiglib_version()
    if field == "optional-dependencies":
        return {
            "cuda": ["pysiglib-cuda==" + version],
            # jax>=0.9.1 is the first release whose XLA FFI framework version is 0.3,
            # matching what our FFI handlers are compiled against. Older jax versions
            # will fail at handler registration with an API-version-mismatch error.
            "jax": ["jax>=0.9.1"],
            "test": ["pytest", "kauri>=2.3.0"],
        }
    if field == "dependencies":
        return ["pysiglib==" + version, "nvidia-cublas-cu12>=12,<13"]
    raise ValueError(
        "only 'optional-dependencies' or 'dependencies' is supported, got "
        + repr(field)
    )


def get_requires_for_dynamic_metadata(_settings: dict[str, Any] | None) -> list[str]:
    return []
