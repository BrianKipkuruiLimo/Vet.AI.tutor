# Start Vet AI Tutor on Windows (works offline once install.bat has run).
# Opens http://localhost:<port> in the browser. Close this window to stop.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = '1'   # the app logs non-ASCII text; the Windows console default would fail on it

function Test-Url([string]$url) {
    try { Invoke-RestMethod -Uri $url -TimeoutSec 2 | Out-Null; return $true } catch { return $false }
}

$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $py)) {
    Write-Host 'The tutor is not installed yet. Double-click install.bat first.' -ForegroundColor Red
    exit 1
}

$env:Path = "$(Join-Path $env:LOCALAPPDATA 'Programs\Ollama');$env:Path"
if (-not (Test-Url 'http://127.0.0.1:11434/api/version')) {
    if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
        Write-Host 'Ollama is not installed. Run install.bat again.' -ForegroundColor Red
        exit 1
    }
    Write-Host 'Starting Ollama...'
    Start-Process -FilePath 'ollama' -ArgumentList 'serve' -WindowStyle Hidden
    for ($i = 0; $i -lt 30 -and -not (Test-Url 'http://127.0.0.1:11434/api/version'); $i++) { Start-Sleep -Seconds 1 }
}

$port = (& $py -c "from vet_ai_tutor.config import API_PORT; print(API_PORT)" | Select-Object -Last 1).Trim()
$url = "http://localhost:$port"

$listener = New-Object System.Net.Sockets.TcpListener([System.Net.IPAddress]::Loopback, [int]$port)
try { $listener.Start(); $listener.Stop() }
catch {
    if (Test-Url "$url/health") {
        Write-Host "Vet AI Tutor is already running. Opening $url"
        Start-Process $url
        exit 0
    }
    Write-Host "Port $port is used by another program. Add the line VET_API_PORT=8001 to a file named .env in this folder, then try again." -ForegroundColor Red
    exit 1
}

Write-Host "Starting Vet AI Tutor on $url (loading the models takes a few seconds)..."
Write-Host 'Keep this window open while you use the tutor. Close it to stop.'
$api = Start-Process -FilePath $py -ArgumentList '-m', 'vet_ai_tutor.api' -NoNewWindow -PassThru
for ($i = 0; $i -lt 120; $i++) {
    if ($api.HasExited) { Write-Host 'The tutor stopped during start-up; see the messages above.' -ForegroundColor Red; exit 1 }
    if (Test-Url "$url/health") { Start-Process $url; break }
    Start-Sleep -Seconds 1
}
$api.WaitForExit()
