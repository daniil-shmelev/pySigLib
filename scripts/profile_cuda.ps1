[CmdletBinding()]
param(
    [ValidateSet("ncu", "nsys")]
    [string]$Tool = "ncu",
    [string]$TestAppPath,
    [string]$DllDir,
    [string[]]$AppArgs = @(),
    [string]$ProfilerPath,
    [string]$ResultRoot,
    [string]$ResultBase,
    [string]$WorkingDirectory,
    [string]$BuildPreset = "windows-test-app-release",
    [switch]$BuildIfMissing,
    [string]$NcuSet,
    [string]$KernelName,
    [string]$KernelId,
    [string]$KernelNameBase = "function",
    [int]$LaunchSkip = 0,
    [int]$LaunchCount = 1,
    [string[]]$NcuArgs = @(),
    [switch]$Assembly,
    [ValidateSet("sass", "ptx", "cuda,sass")]
    [string]$AssemblySource = "sass",
    [string[]]$NcuSourceFolders = @(),
    [string]$NsysTrace = "cuda,nvtx",
    [string]$NsysSample = "none",
    [string]$NsysCpuContextSwitch = "none",
    [string[]]$NsysArgs = @(),
    [switch]$Stats,
    [switch]$ProfilerOutput,
    [switch]$UseProfilerConfig,
    [switch]$DryRun,
    [switch]$ShowCommand,
    [switch]$Help
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $scriptDir ".."))
. (Join-Path $scriptDir "_profile_common.ps1")

function Show-Usage {
    @"
Usage:
  .\scripts\profile_cuda.ps1
  .\scripts\profile_cuda.ps1 -KernelName regex:branched
  .\scripts\profile_cuda.ps1 -Tool nsys
  .\scripts\profile_cuda.ps1 -BuildIfMissing
  .\scripts\profile_cuda.ps1 -DryRun

Important options:
  -Tool ncu                         Use Nsight Compute for kernel metrics.
  -Tool nsys                        Use Nsight Systems for a CUDA timeline.
  -KernelName regex:name            Nsight Compute kernel-name filter.
  -LaunchSkip 0                     Matching kernel launches to skip.
  -LaunchCount 1                    Matching kernel launches to profile.
  -NcuSet full                      Optional Nsight Compute metric set.
  -Assembly                         Write Nsight Compute source or assembly text output.
  -AssemblySource sass              Source view for -Assembly: sass, ptx, or cuda,sass.
  -NcuSourceFolders <dirs>          Source folders to import when -Assembly is set.
  -NsysTrace cuda,nvtx              Nsight Systems trace list.
  -ResultRoot <dir>                 Parent directory, default out\cuda-profile.
  -Stats                            Print Nsight Systems stats tables.
  -ProfilerOutput                   Show raw profiler and target application output.
  -BuildIfMissing                   Build the test app before profiling if needed.
  -DryRun                           Print commands without profiling.
  -ShowCommand                      Print full profiler command during a real run.

The test app receives the DLL directory as its first argument.
Relative paths are resolved from the repository root.
Nsight tools may need an unrestricted process launch. Nsight Compute also
needs NVIDIA GPU performance counter permission for kernel metrics.
"@ | Write-Host
}

function Find-FirstPathFromGlobs {
    param([string[]]$Globs)

    foreach ($glob in $Globs) {
        $match = Get-ChildItem -Path $glob -ErrorAction SilentlyContinue |
            Sort-Object LastWriteTime -Descending |
            Select-Object -First 1
        if ($null -ne $match) {
            return $match.FullName
        }
    }

    return $null
}

function Resolve-NvidiaProfiler {
    param(
        [Parameter(Mandatory = $true)]
        [string]$RequestedTool,
        [string]$RequestedPath,
        [bool]$Required
    )

    if ($RequestedPath) {
        return Resolve-Executable -Name $RequestedPath -Required $Required
    }

    $exeName = if ($RequestedTool -eq "ncu") { "ncu" } else { "nsys" }
    $command = Get-Command $exeName -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -ne $command) {
        return $command.Source
    }

    $programFiles = @(
        [Environment]::GetEnvironmentVariable("ProgramFiles"),
        [Environment]::GetEnvironmentVariable("ProgramFiles(x86)")
    ) | Where-Object { $_ }

    $globs = @()
    foreach ($root in $programFiles) {
        if ($RequestedTool -eq "ncu") {
            $globs += (Join-Path $root "NVIDIA Corporation\Nsight Compute *\ncu.exe")
            $globs += (Join-Path $root "NVIDIA Corporation\Nsight Compute *\target\windows-*\ncu.exe")
        }
        else {
            $globs += (Join-Path $root "NVIDIA Corporation\Nsight Systems *\nsys.exe")
            $globs += (Join-Path $root "NVIDIA Corporation\Nsight Systems *\target-windows-x64\nsys.exe")
        }
    }

    $found = Find-FirstPathFromGlobs -Globs $globs
    if ($found) {
        return $found
    }

    if ($Required) {
        throw "Could not find '$exeName'. Put it on PATH or pass -ProfilerPath."
    }

    return $exeName
}

if ($Help) {
    Show-Usage
    exit 0
}

if ($LaunchSkip -lt 0) {
    throw "-LaunchSkip must be non-negative."
}
if ($LaunchCount -lt 0) {
    throw "-LaunchCount must be non-negative."
}
if ($Assembly -and $Tool -ne "ncu") {
    throw "-Assembly is only supported with -Tool ncu."
}

$testAppRequired = (-not $DryRun) -and (-not $BuildIfMissing)
$testAppFull = Resolve-TestAppPath -RequestedPath $TestAppPath -Required $testAppRequired
if ($BuildIfMissing -and (-not (Test-Path -LiteralPath $testAppFull -PathType Leaf))) {
    Invoke-TestAppBuild -PresetName $BuildPreset -ShouldRun (-not $DryRun)
    $testAppFull = Resolve-TestAppPath -RequestedPath $TestAppPath -Required (-not $DryRun)
}

$dllDirFull = Resolve-DllDirectory -RequestedPath $DllDir -ResolvedTestAppPath $testAppFull -Required (-not $DryRun)
if ((-not $DryRun) -and (-not (Test-DllDirectory -Path $dllDirFull))) {
    throw "DLL directory must contain cpsig.dll and cusig.dll: $dllDirFull"
}

if (-not $WorkingDirectory) {
    $WorkingDirectory = Split-Path -Parent $testAppFull
}
$workingDirectoryFull = ConvertTo-FullPath -Path $WorkingDirectory -BasePath $repoRoot
if ((-not $DryRun) -and (-not (Test-Path -LiteralPath $workingDirectoryFull -PathType Container))) {
    throw "Working directory does not exist: $workingDirectoryFull"
}

if (-not $ResultRoot) {
    $ResultRoot = Join-Path $repoRoot "out\cuda-profile"
}
$resultRootFull = ConvertTo-FullPath -Path $ResultRoot -BasePath $repoRoot

if (-not $ResultBase) {
    $timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
    $ResultBase = "$Tool-$timestamp"
}
$resultBaseFull = ConvertTo-FullPath -Path $ResultBase -BasePath $resultRootFull
$resultParent = Split-Path -Parent $resultBaseFull

$profilerExe = Resolve-NvidiaProfiler -RequestedTool $Tool -RequestedPath $ProfilerPath -Required (-not $DryRun)
$targetArgs = @($dllDirFull) + $AppArgs
$assemblyOutputPath = $null
$assemblyArgs = @()

if ($Tool -eq "ncu") {
    $profilerArgs = @("--force-overwrite")
    if (-not $ProfilerOutput) {
        $profilerArgs += @("--quiet")
    }
    if (-not $UseProfilerConfig) {
        $profilerArgs += @("--config-file", "off")
    }
    $profilerArgs += @("--export", $resultBaseFull)
    if ($NcuSet) {
        $profilerArgs += @("--set", $NcuSet)
    }
    if ($KernelNameBase) {
        $profilerArgs += @("--kernel-name-base", $KernelNameBase)
    }
    if ($KernelName) {
        $profilerArgs += @("--kernel-name", $KernelName)
    }
    if ($KernelId) {
        $profilerArgs += @("--kernel-id", $KernelId)
    }
    if ($LaunchSkip -gt 0) {
        $profilerArgs += @("--launch-skip", [string]$LaunchSkip)
    }
    if ($LaunchCount -gt 0) {
        $profilerArgs += @("--launch-count", [string]$LaunchCount)
    }
    if ($Assembly) {
        if ($NcuSourceFolders.Count -eq 0) {
            $NcuSourceFolders = @("siglib", "plugins\cuda")
        }
        $ncuSourceFoldersFull = Resolve-ExistingPathList -Paths $NcuSourceFolders
        $profilerArgs += @("--import-source", "yes")
        if ($ncuSourceFoldersFull.Count -gt 0) {
            $profilerArgs += @("--source-folders", ($ncuSourceFoldersFull -join ","))
        }
    }
    $profilerArgs += $NcuArgs
    $profilerArgs += @($testAppFull)
    $profilerArgs += $targetArgs
    $expectedFiles = @("$resultBaseFull.ncu-rep")
    if ($Assembly) {
        $safeAssemblySource = $AssemblySource -replace '[^\w.-]', '_'
        $assemblyOutputPath = "$resultBaseFull.source-$safeAssemblySource.txt"
        $expectedFiles += $assemblyOutputPath
        $assemblyArgs = @(
            "--config-file", "off",
            "--import", "$resultBaseFull.ncu-rep",
            "--page", "source",
            "--print-source", $AssemblySource,
            "--log-file", $assemblyOutputPath
        )
    }
}
else {
    $statsValue = if ($Stats) { "true" } else { "false" }
    $profilerArgs = @(
        "profile",
        "--trace=$NsysTrace",
        "--stats=$statsValue",
        "--force-overwrite=true",
        "--output", $resultBaseFull
    )
    if ($NsysSample) {
        $profilerArgs += @("--sample=$NsysSample")
    }
    if ($NsysCpuContextSwitch) {
        $profilerArgs += @("--cpuctxsw=$NsysCpuContextSwitch")
    }
    $profilerArgs += $NsysArgs
    $profilerArgs += @($testAppFull)
    $profilerArgs += $targetArgs
    $expectedFiles = @("$resultBaseFull.nsys-rep")
    if ($Stats) {
        $expectedFiles += "$resultBaseFull.sqlite"
    }
}

Write-Host "CUDA profile"
Write-Host "Tool: $Tool"
Write-Host "Target: $(Format-DisplayPath $testAppFull)"
Write-Host "DLLs: $(Format-DisplayPath $dllDirFull)"
Write-Host "Workdir: $(Format-DisplayPath $workingDirectoryFull)"
if ($Tool -eq "ncu") {
    $kernelFilter = if ($KernelName) { $KernelName } elseif ($KernelId) { $KernelId } else { "all" }
    Write-Host "Filter: kernel=$kernelFilter, skip=$LaunchSkip, count=$LaunchCount"
}
else {
    Write-Host "Trace: $NsysTrace, stats=$Stats"
}
Write-Host "Outputs:"
foreach ($path in $expectedFiles) {
    Write-Host "  $(Format-DisplayPath $path)"
}

if ($DryRun -or $ShowCommand) {
    Write-Host "Profiler command:"
    Write-Host (Format-CommandLine -Command $profilerExe -Arguments $profilerArgs)
    if ($Assembly) {
        Write-Host "Assembly command:"
        Write-Host (Format-CommandLine -Command $profilerExe -Arguments $assemblyArgs)
    }
}

if ($DryRun) {
    exit 0
}

New-Item -ItemType Directory -Force -Path $resultParent | Out-Null

$oldPath = $env:PATH

try {
    $testAppDir = Split-Path -Parent $testAppFull
    $env:PATH = (@($dllDirFull, $testAppDir) + $oldPath) -join [System.IO.Path]::PathSeparator

    Push-Location $workingDirectoryFull
    try {
        Invoke-ExternalCommand -Command $profilerExe -Arguments $profilerArgs -FailureMessage "$Tool failed" -ShowOutput ([bool]$ProfilerOutput)
        if ($Assembly) {
            Invoke-ExternalCommand -Command $profilerExe -Arguments $assemblyArgs -FailureMessage "$Tool assembly report failed" -ShowOutput ([bool]$ProfilerOutput)
        }
        Write-Host "CUDA profile complete."
    }
    finally {
        Pop-Location
    }
}
finally {
    $env:PATH = $oldPath
}
