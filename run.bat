@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   PiVision RPi5 - Industrial Machine Vision (Windows Debug)
echo ============================================================

if not exist "venv\Scripts\python.exe" (
    echo [INFO] Virtual environment belum ditemukan. Membuat venv...
    py -3 -m venv venv || python -m venv venv
    if errorlevel 1 (
        echo [ERROR] Gagal membuat virtual environment. Pastikan Python 3 sudah terpasang.
        pause
        exit /b 1
    )
)

call venv\Scripts\activate.bat
python -c "import PySide6, cv2, numpy" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Menginstal dependensi dari requirements-windows.txt...
    python -m pip install --upgrade pip
    if errorlevel 1 (
        echo [ERROR] Gagal memperbarui pip.
        pause
        exit /b 1
    )
    pip install -r requirements-windows.txt
    if errorlevel 1 (
        echo [ERROR] Gagal menginstal dependensi Python dari requirements-windows.txt.
        pause
        exit /b 1
    )
)

echo [INFO] Menjalankan PiVision (main.py)...
python main.py
if errorlevel 1 (
    echo [ERROR] Aplikasi berhenti dengan error.
    pause
)
