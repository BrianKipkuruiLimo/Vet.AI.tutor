# Vet AI Tutor installer for Windows 10/11. Run once, with an internet
# connection, by double-clicking install.bat. It installs uv (Python manager),
# the app's Python packages, Ollama and the AI models listed in models.txt,
# then adds a "Vet AI Tutor" shortcut to the desktop. After that the tutor
# runs offline: double-click run.bat or the shortcut.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

function Say([string]$msg) { Write-Host ""; Write-Host "==> $msg" -ForegroundColor Cyan }
function Fail([string]$msg) { Write-Host ""; Write-Host "ERROR: $msg" -ForegroundColor Red; exit 1 }
function Test-Ollama {
    try { Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/version' -TimeoutSec 2 | Out-Null; return $true }
    catch { return $false }
}

Say 'Step 1/4: uv (installs Python for this app only)'
$uvBin = Join-Path $env:USERPROFILE '.local\bin'
$env:Path = "$uvBin;$env:Path"
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$uvBin;$env:Path"
}
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { Fail 'uv did not install. See https://docs.astral.sh/uv/ and run install.bat again.' }

Say 'Step 2/4: Python packages (exact versions from uv.lock)'
& uv sync --locked --no-dev
if ($LASTEXITCODE -ne 0) { Fail 'Installing the Python packages failed (see the messages above).' }

Say 'Step 3/4: Ollama (runs the AI models)'
$ollamaDir = Join-Path $env:LOCALAPPDATA 'Programs\Ollama'
$env:Path = "$ollamaDir;$env:Path"
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    $setup = Join-Path $env:TEMP 'OllamaSetup.exe'
    Write-Host 'Downloading the Ollama installer...'
    Invoke-WebRequest -Uri 'https://ollama.com/download/OllamaSetup.exe' -OutFile $setup -UseBasicParsing
    Write-Host 'Follow the Ollama setup window that opens; this script continues when it closes.'
    Start-Process -FilePath $setup -Wait
    $env:Path = "$ollamaDir;$env:Path"
}
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) { Fail 'Ollama did not install. Get it from https://ollama.com/download and run install.bat again.' }
if (-not (Test-Ollama)) {
    Start-Process -FilePath 'ollama' -ArgumentList 'serve' -WindowStyle Hidden
    for ($i = 0; $i -lt 30 -and -not (Test-Ollama); $i++) { Start-Sleep -Seconds 1 }
}
if (-not (Test-Ollama)) { Fail 'Ollama is installed but not running. Start "Ollama" from the Start menu and run install.bat again.' }

Say 'Step 4/4: AI models (about 1.7 GB, downloaded once)'
foreach ($line in Get-Content -LiteralPath 'models.txt') {
    $model = ($line -replace '#.*$', '').Trim()
    if (-not $model) { continue }
    Write-Host "Downloading $model ..."
    & ollama pull $model
    if ($LASTEXITCODE -ne 0) { Fail "Downloading $model failed. Check the internet connection and run install.bat again." }
}

try {
    $desktop = [Environment]::GetFolderPath('Desktop')
    $shell = New-Object -ComObject WScript.Shell
    $link = $shell.CreateShortcut((Join-Path $desktop 'Vet AI Tutor.lnk'))
    $link.TargetPath = Join-Path $PSScriptRoot 'run.bat'
    $link.WorkingDirectory = $PSScriptRoot
    $link.Description = 'Start Vet AI Tutor'
    $link.Save()
    Write-Host 'Added a "Vet AI Tutor" shortcut to the desktop.'
} catch {
    Write-Host 'Could not add a desktop shortcut; use run.bat instead.'
}

Say 'Installed. Start the tutor any time (no internet needed): double-click run.bat or the desktop shortcut.'
