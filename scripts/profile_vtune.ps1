[CmdletBinding()]
param(
    [string]$TestAppPath,
    [string]$DllDir,
    [string[]]$AppArgs = @(),
    [string]$VtunePath,
    [string]$Collection = "hotspots",
    [string]$ResultRoot,
    [string]$ResultDir,
    [string[]]$SearchDir = @(),
    [string[]]$SourceSearchDir = @(),
    [string[]]$Knob = @(),
    [string]$ReportType = "hotspots",
    [string]$GroupBy = "function",
    [string]$LineGroupBy = "source-function,source-line",
    [string]$AssemblyObject,
    [string]$AssemblyGroupBy = "address",
    [ValidateSet("text", "csv")]
    [string]$ReportFormat = "text",
    [int]$ReportWidth = 160,
    [string]$WorkingDirectory,
    [string]$BuildPreset = "windows-test-app-release",
    [switch]$BuildIfMissing,
    [switch]$NoReport,
    [switch]$DryRun,
    [switch]$ShowCommand,
    [switch]$ProfilerOutput,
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
  .\scripts\profile_vtune.ps1
  .\scripts\profile_vtune.ps1 -BuildIfMissing
  .\scripts\profile_vtune.ps1 -TestAppPath .\out\build\windows-cpp-solution\siglib\test_app\Release\test_app.exe
  .\scripts\profile_vtune.ps1 -DllDir .\pysiglib -AppArgs @("extra", "test", "args")

Important options:
  -Collection hotspots              VTune collection type.
  -ResultRoot <dir>                 Parent directory for VTune results, default out\vtune.
  -ResultDir <dir>                  Exact VTune result directory.
  -Knob @("name=value")             Extra VTune collection knobs.
  -GroupBy function                 Report grouping.
  -LineGroupBy source-function,source-line
                                    Extra line-level report grouping. Use "" to disable.
  -AssemblyObject function=name     Generate assembly view for a VTune source object.
  -AssemblyGroupBy address          Assembly report grouping.
  -BuildIfMissing                   Build the test app before profiling if needed.
  -NoReport                         Skip text or CSV report generation.
  -DryRun                           Print commands without running VTune.
  -ShowCommand                      Print full VTune commands during a real run.
  -ProfilerOutput                   Show raw VTune and target application output.

The test app receives the DLL directory as its first argument.
Relative paths are resolved from the repository root.
"@ | Write-Host
}

function Resolve-VTune {
    param(
        [string]$RequestedPath,
        [bool]$Required
    )

    if ($RequestedPath) {
        return Resolve-Executable -Name $RequestedPath -Required $Required
    }

    $command = Get-Command "vtune" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -ne $command) {
        return $command.Source
    }

    $candidates = @()
    if ($env:VTUNE_PROFILER_DIR) {
        $candidates += (Join-Path $env:VTUNE_PROFILER_DIR "bin64\vtune.exe")
    }
    if ($env:ONEAPI_ROOT) {
        $candidates += (Join-Path $env:ONEAPI_ROOT "vtune\latest\bin64\vtune.exe")
    }
    $candidates += "C:\Program Files (x86)\Intel\oneAPI\vtune\latest\bin64\vtune.exe"
    $candidates += "C:\Program Files\Intel\oneAPI\vtune\latest\bin64\vtune.exe"

    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            return (Resolve-Path -LiteralPath $candidate).ProviderPath
        }
    }

    if ($Required) {
        throw "VTune CLI was not found. Put vtune on PATH or pass -VtunePath."
    }

    return "vtune"
}

if ($Help) {
    Show-Usage
    exit 0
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
    $ResultRoot = Join-Path $repoRoot "out\vtune"
}

$resultRootFull = ConvertTo-FullPath -Path $ResultRoot -BasePath $repoRoot
if ($ResultDir) {
    $resultDirFull = ConvertTo-FullPath -Path $ResultDir -BasePath $repoRoot
}
else {
    $timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
    $resultDirFull = Join-Path $resultRootFull "vtune-$Collection-$timestamp"
}

if ((Test-Path -LiteralPath $resultDirFull) -and -not $DryRun) {
    throw "Result directory already exists: $resultDirFull"
}

$vtuneExe = Resolve-VTune -RequestedPath $VtunePath -Required (-not $DryRun)

if ($SearchDir.Count -eq 0) {
    $SearchDir = @(
        $dllDirFull,
        (Split-Path -Parent $testAppFull),
        "out\build",
        "siglib"
    )
}
$searchDirsFull = Resolve-ExistingPathList -Paths $SearchDir

if ($SourceSearchDir.Count -eq 0) {
    $SourceSearchDir = @(
        ".",
        "siglib",
        "siglib\test_app"
    )
}
$sourceSearchDirsFull = Resolve-ExistingPathList -Paths $SourceSearchDir

$targetArgs = @($dllDirFull) + $AppArgs
$collectArgs = @(
    "-collect", $Collection,
    "-result-dir", $resultDirFull,
    "-quiet",
    "-return-app-exitcode"
)
foreach ($dir in $searchDirsFull) {
    $collectArgs += @("-search-dir", $dir)
}
foreach ($value in $Knob) {
    $collectArgs += @("-knob", $value)
}
$collectArgs += @("--", $testAppFull)
$collectArgs += $targetArgs

$reportPaths = @()
$primaryReportPath = $null
$lineReportPath = $null
$assemblyReportPath = $null
$summaryPath = $null
if (-not $NoReport) {
    $reportExtension = if ($ReportFormat -eq "csv") { "csv" } else { "txt" }
    $safeGroupBy = $GroupBy -replace '[^\w.-]', '_'
    $primaryReportPath = Join-Path $resultDirFull ("$ReportType-by-$safeGroupBy.$reportExtension")
    $reportPaths += $primaryReportPath
    if ($LineGroupBy) {
        $safeLineGroupBy = $LineGroupBy -replace '[^\w.-]', '_'
        if ($safeLineGroupBy -ne $safeGroupBy) {
            $lineReportPath = Join-Path $resultDirFull ("$ReportType-by-$safeLineGroupBy.$reportExtension")
            $reportPaths += $lineReportPath
        }
    }
    if ($AssemblyObject) {
        $safeAssemblyObject = $AssemblyObject -replace '[^\w.-]', '_'
        $assemblyReportPath = Join-Path $resultDirFull ("$ReportType-assembly-$safeAssemblyObject.$reportExtension")
        $reportPaths += $assemblyReportPath
    }
    $summaryPath = Join-Path $resultDirFull ("summary.$reportExtension")
    $reportPaths += $summaryPath
}

Write-Host "VTune profile"
Write-Host "Target: $(Format-DisplayPath $testAppFull)"
Write-Host "DLLs: $(Format-DisplayPath $dllDirFull)"
Write-Host "Workdir: $(Format-DisplayPath $workingDirectoryFull)"
Write-Host "Result: $(Format-DisplayPath $resultDirFull)"
if ($NoReport) {
    Write-Host "Reports: disabled"
}
elseif ($reportPaths.Count -gt 0) {
    Write-Host "Reports:"
    foreach ($path in $reportPaths) {
        Write-Host "  $(Format-DisplayPath $path)"
    }
}

if ($DryRun -or $ShowCommand) {
    Write-Host "Collect command:"
    Write-Host (Format-CommandLine -Command $vtuneExe -Arguments $collectArgs)
}

if ($DryRun) {
    exit 0
}

$resultParent = Split-Path -Parent $resultDirFull
New-Item -ItemType Directory -Force -Path $resultParent | Out-Null

$oldPath = $env:PATH

try {
    $testAppDir = Split-Path -Parent $testAppFull
    $env:PATH = (@($dllDirFull, $testAppDir) + $oldPath) -join [System.IO.Path]::PathSeparator

    Push-Location $workingDirectoryFull
    try {
        Invoke-ExternalCommand -Command $vtuneExe -Arguments $collectArgs -FailureMessage "VTune collect failed" -ShowOutput ([bool]$ProfilerOutput)

        if ($NoReport) {
            Write-Host "VTune collection complete."
        }
        else {
            $reportArgs = @(
                "-report", $ReportType,
                "-result-dir", $resultDirFull,
                "-group-by", $GroupBy,
                "-report-output", $primaryReportPath
            )
            if ($ReportFormat -ne "text") {
                $reportArgs += @("-format", $ReportFormat)
            }
            if (($ReportFormat -eq "text") -and ($ReportWidth -gt 0)) {
                $reportArgs += @("-report-width", $ReportWidth)
            }
            foreach ($dir in $sourceSearchDirsFull) {
                $reportArgs += @("-source-search-dir", $dir)
            }
            foreach ($dir in $searchDirsFull) {
                $reportArgs += @("-search-dir", $dir)
            }

            if ($ShowCommand) {
                Write-Host "Report command:"
                Write-Host (Format-CommandLine -Command $vtuneExe -Arguments $reportArgs)
            }
            Invoke-ExternalCommand -Command $vtuneExe -Arguments $reportArgs -FailureMessage "VTune report failed" -ShowOutput ([bool]$ProfilerOutput)

            if ($lineReportPath) {
                $lineReportArgs = @(
                    "-report", $ReportType,
                    "-result-dir", $resultDirFull,
                    "-group-by", $LineGroupBy,
                    "-report-output", $lineReportPath
                )
                if ($ReportFormat -ne "text") {
                    $lineReportArgs += @("-format", $ReportFormat)
                }
                if (($ReportFormat -eq "text") -and ($ReportWidth -gt 0)) {
                    $lineReportArgs += @("-report-width", $ReportWidth)
                }
                foreach ($dir in $sourceSearchDirsFull) {
                    $lineReportArgs += @("-source-search-dir", $dir)
                }
                foreach ($dir in $searchDirsFull) {
                    $lineReportArgs += @("-search-dir", $dir)
                }

                if ($ShowCommand) {
                    Write-Host "Line report command:"
                    Write-Host (Format-CommandLine -Command $vtuneExe -Arguments $lineReportArgs)
                }
                Invoke-ExternalCommand -Command $vtuneExe -Arguments $lineReportArgs -FailureMessage "VTune line report failed" -ShowOutput ([bool]$ProfilerOutput)
            }

            if ($assemblyReportPath) {
                $assemblyReportArgs = @(
                    "-report", $ReportType,
                    "-result-dir", $resultDirFull,
                    "-source-object", $AssemblyObject,
                    "-group-by", $AssemblyGroupBy,
                    "-report-output", $assemblyReportPath
                )
                if ($ReportFormat -ne "text") {
                    $assemblyReportArgs += @("-format", $ReportFormat)
                }
                if (($ReportFormat -eq "text") -and ($ReportWidth -gt 0)) {
                    $assemblyReportArgs += @("-report-width", $ReportWidth)
                }
                foreach ($dir in $sourceSearchDirsFull) {
                    $assemblyReportArgs += @("-source-search-dir", $dir)
                }
                foreach ($dir in $searchDirsFull) {
                    $assemblyReportArgs += @("-search-dir", $dir)
                }

                if ($ShowCommand) {
                    Write-Host "Assembly report command:"
                    Write-Host (Format-CommandLine -Command $vtuneExe -Arguments $assemblyReportArgs)
                }
                Invoke-ExternalCommand -Command $vtuneExe -Arguments $assemblyReportArgs -FailureMessage "VTune assembly report failed" -ShowOutput ([bool]$ProfilerOutput)
            }

            $summaryArgs = @(
                "-report", "summary",
                "-result-dir", $resultDirFull,
                "-report-output", $summaryPath
            )
            if ($ReportFormat -ne "text") {
                $summaryArgs += @("-format", $ReportFormat)
            }
            if (($ReportFormat -eq "text") -and ($ReportWidth -gt 0)) {
                $summaryArgs += @("-report-width", $ReportWidth)
            }

            if ($ShowCommand) {
                Write-Host "Summary command:"
                Write-Host (Format-CommandLine -Command $vtuneExe -Arguments $summaryArgs)
            }
            Invoke-ExternalCommand -Command $vtuneExe -Arguments $summaryArgs -FailureMessage "VTune summary failed" -ShowOutput ([bool]$ProfilerOutput)

            Write-Host "VTune reports written."
        }
    }
    finally {
        Pop-Location
    }
}
finally {
    $env:PATH = $oldPath
}
