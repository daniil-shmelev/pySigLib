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

# Shared helpers dot-sourced by scripts/profile_cuda.ps1 and scripts/profile_vtune.ps1.
# Expects $repoRoot to be defined by the caller.

function ConvertTo-FullPath {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Path,
        [Parameter(Mandatory = $true)]
        [string]$BasePath
    )

    if ([System.IO.Path]::IsPathRooted($Path)) {
        return [System.IO.Path]::GetFullPath($Path)
    }

    return [System.IO.Path]::GetFullPath((Join-Path $BasePath $Path))
}

function Format-DisplayPath {
    param([string]$Path)

    if (-not $Path) {
        return $Path
    }

    $fullPath = [System.IO.Path]::GetFullPath($Path)
    $root = $repoRoot.TrimEnd('\', '/')
    if ($fullPath.Equals($root, [System.StringComparison]::OrdinalIgnoreCase)) {
        return "."
    }
    if ($fullPath.StartsWith($root + "\", [System.StringComparison]::OrdinalIgnoreCase)) {
        return $fullPath.Substring($root.Length + 1)
    }

    return $fullPath
}

function Resolve-Executable {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Name,
        [Parameter(Mandatory = $true)]
        [bool]$Required
    )

    if (Test-Path -LiteralPath $Name -PathType Leaf) {
        return (Resolve-Path -LiteralPath $Name).ProviderPath
    }

    $command = Get-Command $Name -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -ne $command) {
        return $command.Source
    }

    if ($Required) {
        throw "Could not find executable '$Name'."
    }

    return $Name
}

function Get-TestAppCandidates {
    return @(
        "out\build\windows-cpp-solution\siglib\test_app\Release\test_app.exe",
        "out\build\windows-cpp-solution\siglib\test_app\RelWithDebInfo\test_app.exe",
        "out\build\windows-cpp-solution\siglib\test_app\Debug\test_app.exe"
    )
}

function Resolve-TestAppPath {
    param(
        [string]$RequestedPath,
        [bool]$Required
    )

    if ($RequestedPath) {
        $fullPath = ConvertTo-FullPath -Path $RequestedPath -BasePath $repoRoot
        if ((Test-Path -LiteralPath $fullPath -PathType Leaf) -or -not $Required) {
            return $fullPath
        }
        throw "Test app executable does not exist: $fullPath"
    }

    foreach ($candidate in Get-TestAppCandidates) {
        $fullPath = ConvertTo-FullPath -Path $candidate -BasePath $repoRoot
        if (Test-Path -LiteralPath $fullPath -PathType Leaf) {
            return (Resolve-Path -LiteralPath $fullPath).ProviderPath
        }
    }

    $fallback = ConvertTo-FullPath -Path (Get-TestAppCandidates | Select-Object -First 1) -BasePath $repoRoot
    if ($Required) {
        throw "Could not find test_app.exe. Run with -BuildIfMissing or pass -TestAppPath."
    }
    return $fallback
}

function Test-DllDirectory {
    param([string]$Path)

    return (
        (Test-Path -LiteralPath (Join-Path $Path "cpsig.dll") -PathType Leaf) -and
        (Test-Path -LiteralPath (Join-Path $Path "cusig.dll") -PathType Leaf)
    )
}

function Resolve-DllDirectory {
    param(
        [string]$RequestedPath,
        [string]$ResolvedTestAppPath,
        [bool]$Required
    )

    if ($RequestedPath) {
        $fullPath = ConvertTo-FullPath -Path $RequestedPath -BasePath $repoRoot
        if ((Test-Path -LiteralPath $fullPath -PathType Container) -or -not $Required) {
            return $fullPath
        }
        throw "DLL directory does not exist: $fullPath"
    }

    $testAppDir = Split-Path -Parent $ResolvedTestAppPath
    $candidates = @(
        $testAppDir,
        (Join-Path $repoRoot "pysiglib")
    )

    foreach ($candidate in $candidates) {
        if ((Test-Path -LiteralPath $candidate -PathType Container) -and (Test-DllDirectory -Path $candidate)) {
            return (Resolve-Path -LiteralPath $candidate).ProviderPath
        }
    }

    if ($Required) {
        throw "Could not find a DLL directory containing cpsig.dll and cusig.dll."
    }

    return $testAppDir
}

function Format-CommandArg {
    param([string]$Value)

    if ($Value -match '[\s"]') {
        return '"' + ($Value -replace '"', '\"') + '"'
    }

    return $Value
}

function Format-CommandLine {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Command,
        [Parameter(Mandatory = $true)]
        [string[]]$Arguments
    )

    return ((@($Command) + $Arguments) | ForEach-Object { Format-CommandArg $_ }) -join " "
}

function Invoke-ExternalCommand {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Command,
        [Parameter(Mandatory = $true)]
        [string[]]$Arguments,
        [Parameter(Mandatory = $true)]
        [string]$FailureMessage,
        [bool]$ShowOutput = $false
    )

    $output = $null
    if ($ShowOutput) {
        & $Command @Arguments
        $exitCode = $LASTEXITCODE
    }
    else {
        $oldErrorActionPreference = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            $output = & $Command @Arguments 2>&1
            $exitCode = $LASTEXITCODE
        }
        finally {
            $ErrorActionPreference = $oldErrorActionPreference
        }
    }

    if ($exitCode -ne 0) {
        if ((-not $ShowOutput) -and $output) {
            Write-Host "Profiler output tail:"
            $output | Select-Object -Last 40 | ForEach-Object { Write-Host $_ }
        }
        throw "$FailureMessage with exit code $exitCode."
    }
}

function Resolve-ExistingPathList {
    param([string[]]$Paths)

    $resolved = @()
    foreach ($path in $Paths) {
        $fullPath = ConvertTo-FullPath -Path $path -BasePath $repoRoot
        if (Test-Path -LiteralPath $fullPath) {
            $resolved += (Resolve-Path -LiteralPath $fullPath).ProviderPath
        }
    }
    return @($resolved | Select-Object -Unique)
}

function Resolve-ConfigurePresetForBuild {
    param(
        [Parameter(Mandatory = $true)]
        [string]$PresetName
    )

    $presetsPath = Join-Path $repoRoot "CMakePresets.json"
    if (-not (Test-Path -LiteralPath $presetsPath -PathType Leaf)) {
        return $null
    }

    $json = Get-Content -Raw -LiteralPath $presetsPath | ConvertFrom-Json
    $buildPresets = @{}
    foreach ($bp in $json.buildPresets) {
        $buildPresets[$bp.name] = $bp
    }

    $current = $PresetName
    $visited = @{}
    while ($current -and $buildPresets.ContainsKey($current) -and -not $visited.ContainsKey($current)) {
        $visited[$current] = $true
        $bp = $buildPresets[$current]
        if ($bp.PSObject.Properties["configurePreset"] -and $bp.configurePreset) {
            return [string]$bp.configurePreset
        }
        if ($bp.PSObject.Properties["inherits"] -and $bp.inherits) {
            if ($bp.inherits -is [System.Array]) {
                $current = [string]$bp.inherits[0]
            }
            else {
                $current = [string]$bp.inherits
            }
        }
        else {
            break
        }
    }

    return $null
}

function Invoke-TestAppBuild {
    param(
        [Parameter(Mandatory = $true)]
        [string]$PresetName,
        [Parameter(Mandatory = $true)]
        [bool]$ShouldRun
    )

    $cmakeExe = Resolve-Executable -Name "cmake" -Required $ShouldRun
    $configurePreset = Resolve-ConfigurePresetForBuild -PresetName $PresetName
    $needsConfigure = $false
    if ($configurePreset) {
        $cachePath = Join-Path $repoRoot ("out\build\$configurePreset\CMakeCache.txt")
        $needsConfigure = -not (Test-Path -LiteralPath $cachePath -PathType Leaf)
    }

    $configureArgs = @("--preset", $configurePreset)
    $buildArgs = @("--build", "--preset", $PresetName)

    if ($needsConfigure) {
        Write-Host "CMake configure command:"
        Write-Host (Format-CommandLine -Command $cmakeExe -Arguments $configureArgs)
    }
    Write-Host "CMake build command:"
    Write-Host (Format-CommandLine -Command $cmakeExe -Arguments $buildArgs)

    if ($ShouldRun) {
        Push-Location $repoRoot
        try {
            if ($needsConfigure) {
                & $cmakeExe @configureArgs
                if ($LASTEXITCODE -ne 0) {
                    throw "CMake configure failed with exit code $LASTEXITCODE."
                }
            }
            & $cmakeExe @buildArgs
            if ($LASTEXITCODE -ne 0) {
                throw "CMake build failed with exit code $LASTEXITCODE."
            }
        }
        finally {
            Pop-Location
        }
    }
}
