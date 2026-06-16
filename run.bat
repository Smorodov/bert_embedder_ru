@echo off
setlocal enabledelayedexpansion

:: ============================================
:: BERT Minimal - Run All Tests (Single Protocol)
:: ============================================

set SCRIPT_DIR=%~dp0
set BUILD_DIR=%SCRIPT_DIR%build
set BIN_DIR=%BUILD_DIR%\bin
set MODELS_DIR=%SCRIPT_DIR%models

:: Model path
set MODEL_PATH=%MODELS_DIR%\rubert-tiny2_fixed.gguf

:: Create timestamp
for /f "tokens=1-6 delims=:., " %%a in ("%date% %time%") do (
    set YYYY=%%c
    set MM=%%b
    set DD=%%a
    set HH=%%d
    set MN=%%e
    set SS=%%f
)
if "%YYYY%"=="" (
    for /f "tokens=1-3 delims=/. " %%a in ("%date%") do (
        set DD=%%a
        set MM=%%b
        set YYYY=%%c
    )
    set HH=%time:~0,2%
    set MN=%time:~3,2%
    set SS=%time:~6,2%
)
set TIMESTAMP=%YYYY%%MM%%DD%_%HH%%MN%%SS%

:: Single protocol file
set PROTOCOL_FILE=%SCRIPT_DIR%test_protocol_%TIMESTAMP%.txt

echo ================================================================
echo                    BERT Minimal - Test Suite
echo ================================================================
echo.
echo Start time: %date% %time%
echo Model: %MODEL_PATH%
echo Protocol: %PROTOCOL_FILE%
echo.

:: Check build
if not exist "%BIN_DIR%" (
    echo [ERROR] Build directory not found!
    echo Please run build first
    pause
    exit /b 1
)

:: Check model
if not exist "%MODEL_PATH%" (
    echo [ERROR] Model not found: %MODEL_PATH%
    pause
    exit /b 1
)

cd /d "%BIN_DIR%"

:: Create protocol header
(
echo ================================================================
echo BERT MINIMAL - TEST PROTOCOL
echo ================================================================
echo.
echo Date: %date%
echo Time: %time%
echo Model: %MODEL_PATH%
echo.
) > "%PROTOCOL_FILE%"

set PASSED=0
set FAILED=0
set TOTAL=0

:: ============================================
:: TEST 1: Model Loading
:: ============================================
echo [1/6] Running test_load...
set /a TOTAL+=1
(
echo.
echo ================================================================
echo TEST 1: MODEL LOADING
echo ================================================================
echo.
) >> "%PROTOCOL_FILE%"

test_load.exe "%MODEL_PATH%" >> "%PROTOCOL_FILE%" 2>&1
if %errorlevel% equ 0 (
    echo   [OK] PASSED
    echo STATUS: PASSED >> "%PROTOCOL_FILE%"
    set /a PASSED+=1
) else (
    echo   [FAIL] FAILED (error: %errorlevel%)
    echo STATUS: FAILED (error: %errorlevel%) >> "%PROTOCOL_FILE%"
    set /a FAILED+=1
)

:: ============================================
:: TEST 2: Sentence Embeddings
:: ============================================
echo [2/6] Running test_sentence_embeddings...
set /a TOTAL+=1
(
echo.
echo ================================================================
echo TEST 2: SENTENCE EMBEDDINGS
echo ================================================================
echo.
) >> "%PROTOCOL_FILE%"

test_sentence_embeddings.exe "%MODEL_PATH%" >> "%PROTOCOL_FILE%" 2>&1
if %errorlevel% equ 0 (
    echo   [OK] PASSED
    echo STATUS: PASSED >> "%PROTOCOL_FILE%"
    set /a PASSED+=1
) else (
    echo   [FAIL] FAILED (error: %errorlevel%)
    echo STATUS: FAILED (error: %errorlevel%) >> "%PROTOCOL_FILE%"
    set /a FAILED+=1
)

:: ============================================
:: TEST 3: Token Embeddings
:: ============================================
echo [3/6] Running test_token_embeddings...
set /a TOTAL+=1
(
echo.
echo ================================================================
echo TEST 3: TOKEN EMBEDDINGS
echo ================================================================
echo.
) >> "%PROTOCOL_FILE%"

test_token_embeddings.exe "%MODEL_PATH%" >> "%PROTOCOL_FILE%" 2>&1
if %errorlevel% equ 0 (
    echo   [OK] PASSED
    echo STATUS: PASSED >> "%PROTOCOL_FILE%"
    set /a PASSED+=1
) else (
    echo   [FAIL] FAILED (error: %errorlevel%)
    echo STATUS: FAILED (error: %errorlevel%) >> "%PROTOCOL_FILE%"
    set /a FAILED+=1
)

:: ============================================
:: TEST 4: Word Disambiguation
:: ============================================
echo [4/6] Running test_word_disambiguation...
set /a TOTAL+=1
(
echo.
echo ================================================================
echo TEST 4: WORD DISAMBIGUATION
echo ================================================================
echo.
) >> "%PROTOCOL_FILE%"

test_word_disambiguation.exe "%MODEL_PATH%" >> "%PROTOCOL_FILE%" 2>&1
if %errorlevel% equ 0 (
    echo   [OK] PASSED
    echo STATUS: PASSED >> "%PROTOCOL_FILE%"
    set /a PASSED+=1
) else (
    echo   [FAIL] FAILED (error: %errorlevel%)
    echo STATUS: FAILED (error: %errorlevel%) >> "%PROTOCOL_FILE%"
    set /a FAILED+=1
)

:: ============================================
:: TEST 5: Russian Language Tests
:: ============================================
echo [5/6] Running test_russian...
set /a TOTAL+=1
(
echo.
echo ================================================================
echo TEST 5: RUSSIAN LANGUAGE TESTS
echo ================================================================
echo.
) >> "%PROTOCOL_FILE%"

test_russian.exe "%MODEL_PATH%" >> "%PROTOCOL_FILE%" 2>&1
if %errorlevel% equ 0 (
    echo   [OK] PASSED
    echo STATUS: PASSED >> "%PROTOCOL_FILE%"
    set /a PASSED+=1
) else (
    echo   [FAIL] FAILED (error: %errorlevel%)
    echo STATUS: FAILED (error: %errorlevel%) >> "%PROTOCOL_FILE%"
    set /a FAILED+=1
)

:: ============================================
:: TEST 6: Simple Demo
:: ============================================
echo [6/6] Running bert_demo...
set /a TOTAL+=1
(
echo.
echo ================================================================
echo TEST 6: SIMPLE DEMO
echo ================================================================
echo.
) >> "%PROTOCOL_FILE%"

bert_demo.exe "%MODEL_PATH%" "привет мир как дела" >> "%PROTOCOL_FILE%" 2>&1
if %errorlevel% equ 0 (
    echo   [OK] PASSED
    echo STATUS: PASSED >> "%PROTOCOL_FILE%"
    set /a PASSED+=1
) else (
    echo   [FAIL] FAILED (error: %errorlevel%)
    echo STATUS: FAILED (error: %errorlevel%) >> "%PROTOCOL_FILE%"
    set /a FAILED+=1
)

:: ============================================
:: Summary
:: ============================================
(
echo.
echo ================================================================
echo SUMMARY
echo ================================================================
echo.
echo Total tests: %TOTAL%
echo Passed: %PASSED%
echo Failed: %FAILED%
echo.
echo End time: %date% %time%
echo ================================================================
) >> "%PROTOCOL_FILE%"

echo.
echo ================================================================
echo                         TEST SUMMARY
echo ================================================================
echo.
echo   Total tests: %TOTAL%
echo   Passed: %PASSED%
echo   Failed: %FAILED%
echo.
echo   Protocol saved to: %PROTOCOL_FILE%
echo.

if %FAILED% equ 0 (
    echo   All tests PASSED successfully!
) else (
    echo   Some tests FAILED. Check protocol file.
)

echo.
echo End time: %date% %time%
echo.
pause