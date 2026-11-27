@echo off
chcp 65001 >nul
setlocal EnableExtensions
pushd "%~dp0"

set "SERVER_IP=%~1"
:ask_ip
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
set "PYTHONNOUSERSITE=1"
set "FLWR_HOME=%CD%\tmp\flwr_home"
if not exist "%FLWR_HOME%" mkdir "%FLWR_HOME%"
set "PATH=%CD%\python;%CD%\.venv\Scripts;%CD%\..\.venv\Scripts;%PATH%"

set "SUPERNODE="
if exist "python\flower-supernode.exe" set "SUPERNODE=python\flower-supernode.exe"
if "%SUPERNODE%"=="" if exist ".venv\Scripts\flower-supernode.exe" set "SUPERNODE=.venv\Scripts\flower-supernode.exe"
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
echo Thuc thi bang: %SUPERNODE%
echo Thu muc du lieu rieng: tmp\flower_mini\images_client_01
echo Log client 1 se duoc ghi tai: tmp\flower_deploy_logs\client_01_run_*.jsonl
echo ============================================================================

echo [*] Dang kiem tra ket noi TCP toi %SERVER_IP%:9092 ...
powershell -NoProfile -Command "$c = New-Object Net.Sockets.TcpClient; try { $r = $c.BeginConnect('%SERVER_IP%', 9092, $null, $null); if ($r.AsyncWaitHandle.WaitOne(5000) -and $c.Connected) { exit 0 } else { exit 1 } } catch { exit 1 } finally { $c.Close() }"
if errorlevel 1 (
  echo [CANH BAO] Chua noi duoc toi %SERVER_IP%:9092. Kiem tra:
  echo   1. May 1 da chay CHAY_FLOWER_DOC_LAP_MAY1.bat chua?
  echo   2. May 1 da mo tuong lua TCP 9091-9093 chua?
  echo   3. Hai laptop co dang cung mang Wi-Fi/LAN hoac hotspot khong?
)

"%SUPERNODE%" --insecure --superlink "%SERVER_IP%:9092" --port 9095 --node-config "client-id=1 partition-dir='tmp/flower_mini/partition' dataset-root='tmp/flower_mini/images_client_01' seed=42 log-dir='tmp/flower_deploy_logs'"
set "RC=%ERRORLEVEL%"

echo.
echo [THONG BAO] SuperNode Client 1 da dung (ma thoat %RC%). Hay gui tep tmp\flower_deploy_logs\client_01_run_*.jsonl ve May 1.
pause
popd
exit /b %RC%
