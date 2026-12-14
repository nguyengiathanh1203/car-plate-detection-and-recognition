```bat
@echo off
setlocal

echo ==========================================
echo   DOWNLOAD MODEL WEIGHTS
echo ==========================================

where git >nul 2>&1
if errorlevel 1 (
    echo ERROR: Git is not installed.
    pause
    exit /b 1
)

git lfs version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Git LFS is not installed.
    pause
    exit /b 1
)

set "REPO=https://github.com/nguyengiathanh1203/car-plate-detection-and-recognition.git"
set "TEMP=%TEMP%\car-plate-model-download"

if exist "%TEMP%" rmdir /s /q "%TEMP%"

echo.
echo Downloading model weights...

git clone --depth 1 "%REPO%" "%TEMP%"
if errorlevel 1 (
    echo ERROR: Download failed.
    pause
    exit /b 1
)

echo.
echo Copying model weights...

if not exist "backend\models" mkdir "backend\models"
if not exist "backend\models\resnet_training" mkdir "backend\models\resnet_training"

copy /Y "%TEMP%\backend\models\character_detector.pt" "backend\models\character_detector.pt"
copy /Y "%TEMP%\backend\models\plate_detector.pt" "backend\models\plate_detector.pt"
copy /Y "%TEMP%\backend\models\resnet_training\best_model.pth" "backend\models\resnet_training\best_model.pth"

if errorlevel 1 (
    echo ERROR: Could not copy all model files.
    pause
    exit /b 1
)

rmdir /s /q "%TEMP%"

echo.
echo All model weights downloaded successfully!
pause
```