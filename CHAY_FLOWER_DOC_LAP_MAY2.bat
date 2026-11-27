@echo off
chcp 65001 >nul
setlocal EnableExtensions
pushd "%~dp0"

set "SERVER_IP=%~1"
if "%SERVER_IP%"=="" (
  set /p "SERVER_IP=Nhap dia chi IP LAN cua May 1 (SuperLink): "
)
if "%SERVER_IP%"=="" (
  echo [LOI] Chua nhap dia chi IP cua May 1.
  popd
  exit /b 1
)

set "PYTHONPATH=%CD%"
set "CROPFED_ROOT=%CD%"
set "OMP_NUM_THREADS=1"
set "PYTHONIOENCODING=utf-8"
set "PATH=%CD%\.venv\Scripts;%CD%\..\.venv\Scripts;%PATH%"

set "SUPERNODE="
if exist ".venv\Scripts\flower-supernode.exe" set "SUPERNODE=.venv\Scripts\flower-supernode.exe"
if "%SUPERNODE%"=="" if exist "..\.venv\Scripts\flower-supernode.exe" set "SUPERNODE=..\.venv\Scripts\flower-supernode.exe"
if "%SUPERNODE%"=="" set "SUPERNODE=flower-supernode"

if not exist "tmp\flower_mini\images_client_01" (
  echo [LOI] Khong tim thay thu muc anh rieng tmp\flower_mini\images_client_01.
  popd
  exit /b 1
)
if not exist "tmp\flower_deploy_logs" mkdir "tmp\flower_deploy_logs"

echo ============================================================================
echo Flower SuperNode Client 1 - Ket noi toi SuperLink %SERVER_IP%:9092 (--insecure LAN)
echo Thu muc du lieu rieng: tmp\flower_mini\images_client_01
echo Log client 1 se duoc ghi tai: tmp\flower_deploy_logs\client_01_run_*.jsonl
echo ============================================================================

"%SUPERNODE%" --insecure --superlink "%SERVER_IP%:9092" --port 9095 --node-config "client-id=1 partition-dir='tmp/flower_mini/partition' dataset-root='tmp/flower_mini/images_client_01' seed=42 log-dir='tmp/flower_deploy_logs'"
set "RC=%ERRORLEVEL%"

echo.
echo [THONG BAO] SuperNode Client 1 da dung (ma thoat %RC%). Hay gui tep tmp\flower_deploy_logs\client_01_run_*.jsonl ve May 1.
pause
popd
exit /b %RC%
