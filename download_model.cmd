@echo off
chcp 65001 >nul
title Download rubert-tiny2 GGUF model

echo ============================================================
echo Downloading rubert-tiny2 GGUF model
echo ============================================================
echo.

set MODEL_URL=https://huggingface.co/IlyaGusev/rubert_tiny2_gguf/resolve/main/rubert_tiny2_Q4_K_M.gguf
set MODEL_FILE=rubert-tiny2.gguf

echo Downloading from: %MODEL_URL%
echo Saving to: %MODEL_FILE%
echo.

where curl >nul 2>nul
if errorlevel 1 (
    echo ERROR: curl not found. Please install curl or download manually.
    echo Manual download: %MODEL_URL%
    pause
    exit /b 1
)

curl -L -o "%MODEL_FILE%" "%MODEL_URL%"
if errorlevel 1 (
    echo ERROR: Download failed
    pause
    exit /b 1
)

echo.
echo ============================================================
echo Download complete!
echo ============================================================
echo.
echo Model saved as: %MODEL_FILE%
echo.
echo To test the model, run:
echo   build\bin\bert_demo.exe %MODEL_FILE% "привет мир"
echo.
pause