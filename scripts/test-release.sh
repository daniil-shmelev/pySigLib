#!/usr/bin/env bash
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

# Installs the latest pysiglib (including RCs) in an ephemeral venv from PyPI
# or TestPyPI and runs the repository's test suite. Works on Linux and macOS.

set -euo pipefail

read -r -p "Install from production PyPI? [y/n] (n = TestPyPI) " pypi
read -r -p "Install with CUDA support? [y/n] " cuda

packages=(pysiglib)
if [[ "$cuda" =~ ^[yY] ]]; then
    packages+=(pysiglib-cuda)
fi

index_args=()
if [[ ! "$pypi" =~ ^[yY] ]]; then
    index_args=(--index-url https://test.pypi.org/simple/
                --extra-index-url https://pypi.org/simple/)
fi

work_dir="$(mktemp -d "${TMPDIR:-/tmp}/pysiglib-release-test.XXXXXX")"
cleanup() {
    rm -rf "$work_dir"
}
trap cleanup EXIT

venv_dir="$work_dir/venv"
repo_dir="$work_dir/repo"
python3 -m venv "$venv_dir"
venv_python="$venv_dir/bin/python"

"$venv_python" -m pip install --upgrade pip
"$venv_python" -m pip install --pre "${index_args[@]}" "${packages[@]}"
"$venv_python" -m pip install pytest 'kauri>=2.3.0' 'jax>=0.9.1'

git clone --depth 1 --branch main https://github.com/daniil-shmelev/pySigLib.git "$repo_dir"

(
    cd "$work_dir"
    "$venv_python" -m pytest "$repo_dir/tests" -v
)

read -r -p "Press Enter to close..."
