@echo off
echo ========================================
echo Git Push with LFS Support
echo ========================================
echo.

:: Check if Git LFS is installed
echo [1/5] Checking Git LFS...
git lfs version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Git LFS is not installed!
    echo Please install Git LFS from: https://git-lfs.github.com/
    pause
    exit /b 1
)
echo Git LFS is installed.
echo.

:: Check if .gitattributes exists
echo [2/5] Checking .gitattributes...
if not exist .gitattributes (
    echo WARNING: .gitattributes not found!
    echo Creating default .gitattributes...
    (
        echo *.bin filter=lfs diff=lfs merge=lfs -text
        echo *.safetensors filter=lfs diff=lfs merge=lfs -text
        echo *.gguf filter=lfs diff=lfs merge=lfs -text
        echo *.pt filter=lfs diff=lfs merge=lfs -text
        echo *.pth filter=lfs diff=lfs merge=lfs -text
    ) > .gitattributes
    git add .gitattributes
)
echo.

:: Check if large files are tracked by LFS
echo [3/5] Checking LFS tracking...
git lfs track "*.bin" >nul 2>&1
git lfs track "*.safetensors" >nul 2>&1
git lfs track "*.gguf" >nul 2>&1
git lfs track "*.pt" >nul 2>&1
git lfs track "*.pth" >nul 2>&1
echo.

:: Show what will be pushed
echo [4/5] Files to be pushed:
echo.
echo Large files in LFS:
git lfs ls-files
echo.
echo Changed files:
git status --short
echo.

:: Ask for confirmation
echo [5/5] Ready to push!
echo.
echo WARNING: Pushing large files may take time.
echo Files in LFS will be uploaded to GitHub LFS storage.
echo.
choice /C YN /M "Continue with push"
if errorlevel 2 goto :cancel

:: Add all changes
echo.
echo Adding all files...
git add .

:: Check if there are large files not in LFS
echo.
echo Checking for large files not in LFS...
for /f "tokens=*" %%i in ('git ls-files --others --exclude-standard') do (
    for %%f in (%%i) do (
        if %%~zf GTR 104857600 (
            echo WARNING: File %%i is larger than 100MB and may not be in LFS!
        )
    )
)

:: Commit if there are changes
git diff --cached --quiet
if errorlevel 1 (
    echo Creating commit...
    git commit -m "Update project files"
) else (
    echo No changes to commit.
)

:: Push to GitHub
echo.
echo Pushing to GitHub...
git push -u origin main

if errorlevel 1 (
    echo.
    echo ========================================
    echo PUSH FAILED!
    echo ========================================
    echo.
    echo Possible issues:
    echo 1. GitHub LFS quota exceeded ^(1GB free^)
    echo 2. Network connection problems
    echo 3. Authentication failed
    echo.
    echo Check: git lfs env
    pause
    exit /b 1
)

echo.
echo ========================================
echo PUSH SUCCESSFUL!
echo ========================================
echo.
echo Next steps:
echo 1. Check on GitHub: https://github.com/Smorodov/bert_embedder_ru
echo 2. Verify LFS files: git lfs ls-files
echo.
pause
exit /b 0

:cancel
echo.
echo Push cancelled.
pause