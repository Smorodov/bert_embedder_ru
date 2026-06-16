@echo off
echo ========================================
echo Git Repository Initialization with LFS
echo ========================================
echo.

:: 1. Initialize Git
echo [1/8] Initializing Git repository...
git init
echo.

:: 2. Setup Git LFS
echo [2/8] Installing Git LFS...
git lfs install
echo.

:: 3. Create .gitattributes for large files
echo [3/8] Creating .gitattributes...
(
echo # Machine learning models
echo *.bin filter=lfs diff=lfs merge=lfs -text
echo *.safetensors filter=lfs diff=lfs merge=lfs -text
echo *.gguf filter=lfs diff=lfs merge=lfs -text
echo *.pt filter=lfs diff=lfs merge=lfs -text
echo *.pth filter=lfs diff=lfs merge=lfs -text
echo.
echo # Executable files ^(optional^)
echo *.exe filter=lfs diff=lfs merge=lfs -text
) > .gitattributes
echo.

:: 4. Create .gitignore
echo [4/8] Creating .gitignore...
(
echo # Build artifacts
echo build/
echo *.o
echo *.obj
echo *.exe
echo *.dll
echo *.so
echo *.dylib
echo *.a
echo *.lib
echo.
echo # CMake
echo CMakeCache.txt
echo CMakeFiles/
echo cmake_install.cmake
echo Makefile
echo compile_commands.json
echo.
echo # DPL tools ^(excluded^)
echo DPL_tools/
echo *.dpl
echo dplcreator.cfg
echo.
echo # Logs and temp files
echo *.log
echo test_results_*.log
echo *_protocol_*.txt
echo *.tmp
echo *.temp
echo.
echo # Scripts ^(except main ones^)
echo create.cmd
echo run_patch.cmd
echo.
echo # Models ^(will be in Git LFS^)
echo models/*.gguf
echo models/*.bin
echo models/*.safetensors
echo .cache/
echo.
echo # IDE
echo .vscode/
echo .idea/
echo *.swp
echo *.swo
echo *~
echo .DS_Store
echo Thumbs.db
) > .gitignore
echo.

:: 5. Add files
echo [5/8] Adding files to Git...
git add .gitattributes
git add .gitignore
git add *.txt *.md CMakeLists.txt
git add src/ tests/
git add build.cmd download_model.cmd
echo.

:: 6. Create commit
echo [6/8] Creating first commit...
git commit -m "Initial commit: bert_embedder_ru project with Git LFS"
echo.

:: 7. Rename branch to main
echo [7/8] Setting branch to main...
git branch -M main
echo.

:: 8. Add remote repository
echo [8/8] Adding remote origin...
git remote add origin https://github.com/Smorodov/bert_embedder_ru.git
echo.

echo ========================================
echo DONE! Repository initialized.
echo ========================================
echo.
echo Next steps:
echo 1. Check status: git status
echo 2. Add large files to LFS: git add models/rubert-tiny2/*.bin
echo 3. Commit: git commit -m "Add model files"
echo 4. Push to GitHub: git push -u origin main
echo.
pause