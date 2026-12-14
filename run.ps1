$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$projectPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) {
    throw 'Chưa có môi trường Python .venv. Xem README.md để cài đặt.'
}
Write-Host 'Mở giao diện tại http://127.0.0.1:8000 (Ctrl+C để dừng)'
& $projectPython -m uvicorn backend.src.main:app --host 127.0.0.1 --port 8000
