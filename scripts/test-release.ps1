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

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Invoke-Checked {
    param([scriptblock]$Command)
    & $Command
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code $LASTEXITCODE."
    }
}

$pypi = Read-Host -Prompt "Install from production PyPI? [y/n] (n = TestPyPI)"
$useTestPyPI = -not ($pypi -match '^[yY]')

$cuda = Read-Host -Prompt "Install with CUDA support? [y/n]"
$installCuda = ($cuda -match '^[yY]')

$packages = @('pysiglib')
if ($installCuda) { $packages += 'pysiglib-cuda' }

$indexArgs = @()
if ($useTestPyPI) {
    $indexArgs = @(
        '--index-url', 'https://test.pypi.org/simple/',
        '--extra-index-url', 'https://pypi.org/simple/'
    )
}

$workDir = Join-Path $env:TEMP ("pysiglib-release-test-" + [Guid]::NewGuid().ToString("N"))
$venvDir = Join-Path $workDir "venv"
$repoDir = Join-Path $workDir "repo"
$venvPython = Join-Path $venvDir "Scripts\python.exe"

try {
    New-Item -ItemType Directory -Force -Path $workDir | Out-Null
    Invoke-Checked { python -m venv $venvDir }
    Invoke-Checked { & $venvPython -m pip install --upgrade pip }
    Invoke-Checked { & $venvPython -m pip install --pre @indexArgs @packages }
    Invoke-Checked { & $venvPython -m pip install pytest 'kauri>=2.3.0' 'jax>=0.9.1' }
    Invoke-Checked { git clone --depth 1 --branch main https://github.com/daniil-shmelev/pySigLib.git $repoDir }

    Push-Location $workDir
    try {
        Invoke-Checked { & $venvPython -m pytest (Join-Path $repoDir "tests") -v }
    }
    finally {
        Pop-Location
    }
}
finally {
    if (Test-Path -LiteralPath $workDir) {
        Remove-Item -Recurse -Force $workDir
    }
    Read-Host -Prompt "Press Enter to close"
}
