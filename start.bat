@echo off
chcp 65001 >nul
title Toplu AI Remove - nArt
cd /d "%~dp0"

if not exist "%~dp0toplu_remove.py" (
    echo.
    echo  HATA: toplu_remove.py bu klasorde bulunamadi!
    echo.
    echo  Buyuk ihtimalle start.bat'i ZIP dosyasinin ICINDEN calistirdiniz.
    echo  COZUM: ZIP'e sag tik - "Tumunu ayikla" - cikan klasordeki start.bat'i calistirin.
    echo.
    pause
    exit /b 1
)
if not exist "%~dp0requirements.txt" (
    echo HATA: requirements.txt bulunamadi! Tum dosyalar ayni klasorde olmali.
    pause
    exit /b 1
)

set "PYEXE=%~dp0venv\Scripts\python.exe"

if not exist "%PYEXE%" (
    echo [KURULUM] Sanal ortam olusturuluyor...
    py -3 -m venv "%~dp0venv" 2>nul || python -m venv "%~dp0venv"
)
if not exist "%PYEXE%" (
    echo.
    echo HATA: Python bulunamadi veya sanal ortam olusturulamadi.
    echo https://python.org adresinden Python 3.10+ kurun ve kurulumda
    echo "Add Python to PATH" kutusunu isaretleyin. Sonra bu dosyayi tekrar calistirin.
    echo Sorun devam ederse "venv" klasorunu silip yeniden deneyin.
    pause
    exit /b 1
)

REM --- Paketler eksiksiz mi? (dogrudan venv'in kendi python'u ile kontrol) ---
"%PYEXE%" -c "import numpy, cv2, PIL" >nul 2>&1
if errorlevel 1 (
    echo.
    echo [KURULUM] Paketler yukleniyor/tamamlaniyor...
    echo (torch buyuktur, ilk kurulum birkac dakika surebilir)
    echo.
    "%PYEXE%" -m pip install --upgrade pip
    "%PYEXE%" -m pip install -r "%~dp0requirements.txt"
    "%PYEXE%" -c "import numpy, cv2, PIL" >nul 2>&1
    if errorlevel 1 (
        echo.
        echo HATA: Paket kurulumu tamamlanamadi.
        echo 1^) Internet baglantinizi kontrol edin
        echo 2^) "venv" klasorunu silin ve start.bat'i tekrar calistirin
        pause
        exit /b 1
    )
)

echo.
echo [BASLATILIYOR] Toplu AI Remove...
echo (Ilk "TUMUNU ISLE" tiklamasinda AI modeli ~200 MB indirilir, sadece 1 kez.)
echo.
"%PYEXE%" "%~dp0toplu_remove.py"

if errorlevel 1 pause
