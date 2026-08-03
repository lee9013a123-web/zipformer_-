param(
    [ValidateSet('auto', 'cpu')]
    [string]$Device = 'auto',
    [switch]$SkipModels
)

$ErrorActionPreference = 'Stop'
$RootDir = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$VenvDir = Join-Path $RootDir '.venv'
$IcefallDir = Join-Path $RootDir 'third_party\icefall'

# The matching prebuilt Windows k2 wheel is CPU-only. Production NVIDIA GPU
# deployment is supported by setup.sh on Linux.
py -3.10 -m venv $VenvDir
$PythonExe = Join-Path $VenvDir 'Scripts\python.exe'
& $PythonExe -m pip install --upgrade pip wheel setuptools
& $PythonExe -m pip install torch==2.3.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cpu
& $PythonExe -m pip install 'k2==1.24.4.dev20240606+cpu.torch2.3.1' -f https://k2-fsa.github.io/k2/cpu.html

New-Item -ItemType Directory -Force -Path (Join-Path $RootDir 'third_party') | Out-Null
if (-not (Test-Path -LiteralPath (Join-Path $IcefallDir '.git'))) {
    git clone https://github.com/k2-fsa/icefall.git $IcefallDir
}
git -C $IcefallDir fetch origin c13c7aa30b2845c2a6abfadaee2ebf98804d889b
git -C $IcefallDir checkout --detach c13c7aa30b2845c2a6abfadaee2ebf98804d889b

# Git for Windows can check repository symlinks out as one-line text files.
# Materialize only those placeholders so the icefall recipe remains importable
# even when Windows Developer Mode is disabled.
$IcefallRoot = (Resolve-Path -LiteralPath $IcefallDir).Path
$SymlinkRows = git -C $IcefallDir ls-files -s
foreach ($Row in $SymlinkRows) {
    if ($Row -notmatch '^120000\s+\S+\s+\d+\t(.+)$') { continue }
    $RelativeFile = $Matches[1]
    $LinkFile = Join-Path $IcefallDir $RelativeFile
    $LinkItem = Get-Item -LiteralPath $LinkFile
    if ($LinkItem.LinkType -eq 'SymbolicLink') { continue }
    $LinkTarget = (Get-Content -LiteralPath $LinkFile -Raw).Trim()
    $ResolvedTarget = [IO.Path]::GetFullPath((Join-Path $LinkItem.DirectoryName $LinkTarget))
    if (-not $ResolvedTarget.StartsWith($IcefallRoot + [IO.Path]::DirectorySeparatorChar)) {
        throw "Unsafe icefall symlink target: $ResolvedTarget"
    }
    Copy-Item -LiteralPath $ResolvedTarget -Destination $LinkFile -Force
}

& $PythonExe -m pip install -r (Join-Path $IcefallDir 'requirements.txt')
& $PythonExe -m pip install -e $RootDir
if (-not $SkipModels) {
    Push-Location $RootDir
    try {
        & $PythonExe scripts\download_models.py
    } finally {
        Pop-Location
    }
}

Write-Host 'Setup complete (Windows CPU).'
Write-Host "Run: $VenvDir\Scripts\zipformer-stt.exe doctor"
