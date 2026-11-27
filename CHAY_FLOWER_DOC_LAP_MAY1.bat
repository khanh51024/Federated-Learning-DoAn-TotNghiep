@echo off
chcp 65001 >nul
setlocal EnableExtensions
pushd "%~dp0"

set "ALGO=%~1"
if "%ALGO%"=="" set "ALGO=fedavg"
set "ROUNDS=%~2"
if "%ROUNDS%"=="" set "ROUNDS=5"

set "MU=0.0"
if /I "%ALGO%"=="fedprox" set "MU=0.01"

set "PYTHONPATH=%CD%"
set "CROPFED_ROOT=%CD%"
set "OMP_NUM_THREADS=1"
set "PYTHONIOENCODING=utf-8"
set "FLWR_HOME=%CD%\tmp\flwr_home"
set "PATH=%CD%\.venv\Scripts;%PATH%"

if not exist ".venv\Scripts\flower-superlink.exe" (
  echo [LOI] Khong tim thay .venv\Scripts\flower-superlink.exe. Hay kich hoat / cai dat .venv voi flwr 1.36.0.
  popd
  exit /b 1
)

if not exist "tmp\flower_mini\partition\global_val.csv" (
  echo [*] Dang tao du lieu mini train+val (alpha=0.1, clients 0 va 1)...
  ".venv\Scripts\python.exe" scripts\make_mini_partition.py --clients 0,1
  if errorlevel 1 (
    echo [LOI] Khong tao duoc du lieu mini.
    popd
    exit /b 1
  )
)

if not exist "%FLWR_HOME%" mkdir "%FLWR_HOME%"
(
  echo [superlink]
  echo default = "local-deployment"
  echo.
  echo [superlink.local-deployment]
  echo address = "127.0.0.1:9093"
  echo insecure = true
) > "%FLWR_HOME%\config.toml"

if not exist "tmp\flower_deploy_logs" mkdir "tmp\flower_deploy_logs"

echo ============================================================================
echo Flower doc lap (SuperLink + SuperNode) - Che do: %ALGO% (proximal-mu=%MU%), %ROUNDS% vong
echo Luu y: dang chay che do --insecure tren mang LAN noi bo.
echo Hay mo tuong lua Windows cho cac cong TCP 9091-9093 tren May 1.
echo Cac dia chi IPv4 cua May 1:
ipconfig | findstr /i "IPv4"
echo ============================================================================

start "CropFed SuperLink (May 1)" cmd /k .venv\Scripts\flower-superlink.exe --insecure --isolation subprocess --disable-runtime-dependency-installation --fleet-api-address 0.0.0.0:9092 --control-api-address 0.0.0.0:9093
timeout /t 3 /nobreak >nul
start "CropFed SuperNode Client 0 (May 1)" cmd /k .venv\Scripts\flower-supernode.exe --insecure --superlink 127.0.0.1:9092 --port 9094 --node-config "client-id=0 partition-dir='tmp/flower_mini/partition' dataset-root='tmp/flower_mini/images_client_00' seed=42 log-dir='tmp/flower_deploy_logs'"

echo.
echo [*] Hay chay CHAY_FLOWER_DOC_LAP_MAY2.bat tren May 2 va doi SuperNode Client 1 ket noi xong.
pause

echo [*] Bat dau chay flwr run (%ALGO%, %ROUNDS% vong)...
".venv\Scripts\flwr.exe" run flower_deploy local-deployment --stream --run-config "num-server-rounds=%ROUNDS% local-epochs=2 proximal-mu=%MU% seed=42 pretrained-init=true"
set "RC=%ERRORLEVEL%"

echo.
echo [XONG] Ma thoat: %RC%. Log server va client 0 nam trong thu muc: tmp\flower_deploy_logs\
echo Dung quen lay them log client_01_*.jsonl tu May 2 (tmp\flower_deploy_logs\) va gui ve de tong hop bao cao.
pause
popd
exit /b %RC%
