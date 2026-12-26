<#
.SYNOPSIS
    Build CraftZero Rust inference release binaries for generic x86-64, AVX2 (x86-64-v3),
    and AVX-512 (x86-64-v4) with optional Profile-Guided Optimization (PGO) and fat LTO.
#>
param(
    [string]$OutDir = "",
    [string]$Model = "",
    [string]$Cases = "",
    [string]$VectorsDir = "",
    [string[]]$Targets = @("generic", "avx2", "avx512"),
    [switch]$NoPgo,
    [switch]$SkipProfileCollect
)

$ErrorActionPreference = "Stop"
$InferenceRoot = Split-Path -Parent $PSScriptRoot
$RepoRoot = Split-Path -Parent $InferenceRoot
if (-not $OutDir) { $OutDir = Join-Path $InferenceRoot "target\dist-bins" }
if (-not $Model) { $Model = Join-Path $RepoRoot "runs\v4\exit44_soup\exit44_soup.safetensors" }
if (-not $Cases) { $Cases = Join-Path $RepoRoot "scratch\parity_vectors\val7x_cases.json" }
if (-not $VectorsDir) { $VectorsDir = Join-Path $RepoRoot "scratch\parity_vectors" }

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$ManifestPath = Join-Path $InferenceRoot "Cargo.toml"
$TargetMap = @{
    "generic" = @{ Cpu = "";            Suffix = "craftzero-serve-win-x64.exe";        BenchSuffix = "craftzero-bench-win-x64.exe" }
    "avx2"    = @{ Cpu = "x86-64-v3";   Suffix = "craftzero-serve-win-x64-avx2.exe";   BenchSuffix = "craftzero-bench-win-x64-avx2.exe" }
    "avx512"  = @{ Cpu = "x86-64-v4";   Suffix = "craftzero-serve-win-x64-avx512.exe"; BenchSuffix = "craftzero-bench-win-x64-avx512.exe" }
}

$Sysroot = (& rustc --print sysroot).Trim()
$LlvmProfdata = Join-Path $Sysroot "lib\rustlib\x86_64-pc-windows-msvc\bin\llvm-profdata.exe"
$UsePgo = (-not $NoPgo) -and (Test-Path $LlvmProfdata)
if (-not $NoPgo -and -not (Test-Path $LlvmProfdata)) {
    Write-Warning "llvm-profdata.exe not found at $LlvmProfdata; run 'rustup component add llvm-tools-preview' for PGO. Falling back to non-PGO."
}

$ProfDir = Join-Path $InferenceRoot "target\pgo-data"
$MergedProf = Join-Path $ProfDir "merged.profdata"
$CacheDir = Join-Path $InferenceRoot "target\pgo-solver-cache"

function Invoke-CargoBuild {
    param([string]$RustFlags, [string[]]$Packages, [bool]$FatLto)
    $prevFlags = $env:RUSTFLAGS
    $prevLto = $env:CARGO_PROFILE_RELEASE_LTO
    $prevCgu = $env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS
    try {
        $env:RUSTFLAGS = $RustFlags
        if ($FatLto) {
            $env:CARGO_PROFILE_RELEASE_LTO = "fat"
            $env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = "1"
        }
        $pkgArgs = @()
        foreach ($p in $Packages) { $pkgArgs += @("-p", $p) }
        & cargo build --manifest-path $ManifestPath --release @pkgArgs
        if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE" }
    } finally {
        $env:RUSTFLAGS = $prevFlags
        $env:CARGO_PROFILE_RELEASE_LTO = $prevLto
        $env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = $prevCgu
    }
}

if ($UsePgo -and -not $SkipProfileCollect) {
    Write-Host "=== [PGO 1/2] Collecting profile data ===" -ForegroundColor Cyan
    if (Test-Path $ProfDir) { Remove-Item -Recurse -Force $ProfDir }
    New-Item -ItemType Directory -Force -Path $ProfDir | Out-Null

    $genFlags = "-C profile-generate=$ProfDir"
    Invoke-CargoBuild -RustFlags $genFlags -Packages @("craftzero-bench", "craftzero-serve") -FatLto $false

    $benchExe = Join-Path $InferenceRoot "target\release\craftzero-bench.exe"
    if (Test-Path $Model) {
        if ($Test_Cache = Test-Path $CacheDir) { Remove-Item -Recurse -Force $CacheDir }
        if (Test-Path $VectorsDir) {
            & $benchExe parity --vectors-dir $VectorsDir --model $Model
            if ($LASTEXITCODE -ne 0) { throw "PGO parity collection failed" }
        }
        if (Test-Path $Cases) {
            & $benchExe val7x --cases $Cases --model $Model --seeds 2 --sims 192 --threads 0 --serial-lat-seeds 2
            if ($LASTEXITCODE -ne 0) { throw "PGO val7x collection failed" }
        }
    } else {
        Write-Warning "Model not found at $Model; skipping PGO workload."
        $UsePgo = $false
    }

    if ($UsePgo) {
        $profraws = Get-ChildItem -Path $ProfDir -Filter "*.profraw"
        if ($profraws.Count -eq 0) {
            Write-Warning "No .profraw files generated; disabling PGO."
            $UsePgo = $false
        } else {
            & $LlvmProfdata merge -o $MergedProf ($profraws | ForEach-Object { $_.FullName })
            if ($LASTEXITCODE -ne 0) { throw "llvm-profdata merge failed" }
            Write-Host "Merged $($profraws.Count) profile files -> $MergedProf" -ForegroundColor Green
        }
    }
}

if ($UsePgo -and -not (Test-Path $MergedProf)) {
    throw "Merged profile data not found at $MergedProf"
}

$Targets = @($Targets | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ })

foreach ($t in $Targets) {
    if (-not $TargetMap.ContainsKey($t)) { throw "Unknown target '$t'" }
    $cfg = $TargetMap[$t]
    $flags = @()
    if ($cfg.Cpu) { $flags += "-C target-cpu=$($cfg.Cpu)" }
    if ($UsePgo) {
        $flags += "-C profile-use=$MergedProf"
        $flags += "-C llvm-args=-pgo-warn-missing-function=false"
    }
    $flagStr = $flags -join " "
    $label = if ($UsePgo) { "$t + PGO + fat LTO" } else { "$t + fat LTO" }
    Write-Host "=== Building $label ($flagStr) ===" -ForegroundColor Cyan

    Invoke-CargoBuild -RustFlags $flagStr -Packages @("craftzero-serve", "craftzero-bench") -FatLto $true

    Copy-Item -Force (Join-Path $InferenceRoot "target\release\craftzero-serve.exe") (Join-Path $OutDir $cfg.Suffix)
    Copy-Item -Force (Join-Path $InferenceRoot "target\release\craftzero-bench.exe") (Join-Path $OutDir $cfg.BenchSuffix)
    $szMb = [math]::Round((Get-Item (Join-Path $OutDir $cfg.Suffix)).Length / 1MB, 2)
    Write-Host "  -> $($cfg.Suffix) ($szMb MB)" -ForegroundColor Green
}

Write-Host "All requested builds finished in $OutDir" -ForegroundColor Green
