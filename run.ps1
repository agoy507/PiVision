# ============================================================
#   PiVision RPi5 - Industrial Machine Vision (Windows Debug)
# ============================================================
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  PiVision RPi5 - Industrial Machine Vision (Windows Debug)" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

if (-not (Test-Path ".\venv\Scripts\python.exe")) {
    Write-Host "[INFO] Virtual environment belum ditemukan. Membuat venv..." -ForegroundColor Yellow
    try {
        & py -3 -m venv venv
    } catch {
        & python -m venv venv
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Gagal membuat virtual environment. Pastikan Python 3 sudah terpasang."
    }
}

& .\venv\Scripts\python.exe -c "import PySide6, cv2, numpy" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[INFO] Menginstal dependensi dari requirements-windows.txt..." -ForegroundColor Yellow
    & .\venv\Scripts\python.exe -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) {
        throw "Gagal memperbarui pip."
    }
    & .\venv\Scripts\python.exe -m pip install -r requirements-windows.txt
    if ($LASTEXITCODE -ne 0) {
        throw "Gagal menginstal dependensi Python dari requirements-windows.txt."
    }
}

Write-Host "[INFO] Menjalankan PiVision (main.py)..." -ForegroundColor Green
& .\venv\Scripts\python.exe main.py
if ($LASTEXITCODE -ne 0) {
    throw "Aplikasi berhenti dengan kode exit $LASTEXITCODE."
}
