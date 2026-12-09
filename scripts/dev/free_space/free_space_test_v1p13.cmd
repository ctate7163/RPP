@echo off
rem D:\rover_blocks\_transfer\free_space_test_v1p13.cmd (8 Dec 2026; Christian 21:34: "Add the free space check").
rem Runs the free-space check on the clouds of Sol0474 (Rockytop: 321 unsupported walls left) and Sol0052 (Van Zyl:
rem the control, almost no spikes) and reports, changing no station and nothing published:
rem   D:\rover_stations\<station>\free_space_test.json   points dropped by range and height; mesh.ply's walls that lose their hold
rem   D:\rover_stations\<station>\free_space_dropped.npy the dropped points (for the station run later)
rem   D:\code\RPP\Claude outputs\<station>_free_space_test.png   the map from above
rem Waits until pf3c_v1p13.cmd has ended (Christian: the special runs after the two calibration studies);
rem "free_space_test_v1p13.cmd now" starts at once.  The code: free_space.py and free_space_test.py of
rem D:\rover_blocks\_transfer\free_space, with the bundle e checkout for the rest.  About 15-30 min a station.
set "CODE=D:\code\RPP_align13"
setlocal EnableDelayedExpansion
set "T=D:\rover_blocks\_transfer"
set "NB="
for /f "delims=" %%b in ('dir /b /a-d /o-d "%T%\rpp_v1p13_*.bundle" 2^>nul') do if not defined NB set "NB=%%b"
if not defined NB ( echo no rpp_v1p13_*.bundle in %T% & pause & exit /b 2 )
if not exist "%CODE%\.git" git clone -q D:\code\RPP "%CODE%"
if not exist "%CODE%\.git" ( echo could not clone D:\code\RPP to %CODE% & pause & exit /b 2 )
git -C "%CODE%" fetch -q "%T%\%NB%" +v1p13:refs/remotes/bundle/v1p13
if errorlevel 1 ( echo fetch of %NB% failed & pause & exit /b 2 )
git -C "%CODE%" checkout -q -f -B v1p13 refs/remotes/bundle/v1p13
for /f %%h in ('git -C "%CODE%" rev-parse --short HEAD') do set "HEAD=%%h"
echo code %NB% (%HEAD%) in %CODE%
for %%F in (rpp_python.txt rpp_pds.txt rpp_scapes.txt rpp_cmods.txt) do if exist "D:\code\RPP\scripts\windows\%%F" copy /y "D:\code\RPP\scripts\windows\%%F" "%CODE%\scripts\windows\%%F" >nul
call "%CODE%\scripts\windows\rpp_env.bat"
set "PYTHONPATH=%CODE%\src"
set "RPP_HOME=%CODE%"
cd /d "%CODE%"
set "STATUS=%T%\free_space_test_status.txt"
if /i "%~1"=="now" goto run
>> "%STATUS%" echo %DATE% %TIME% waiting for pf3c to end
:wait
findstr /c:"zoom_summary" /c:"FAILED" "%T%\pf3c_status.txt" >nul 2>&1 && goto run
rem (ping, not timeout: the queue gives no console input, and timeout refuses to run without one)
ping -n 301 127.0.0.1 >nul
goto wait
:run
>> "%STATUS%" echo %DATE% %TIME% started %NB% (%HEAD%)
for %%S in (Sol0474 Sol0052) do (
  python "%T%\free_space\free_space_test.py" --station "D:\rover_stations\%%S" > "D:\rover_stations\%%S\free_space_test_log.txt" 2>&1
  >> "%STATUS%" echo !DATE! !TIME! %%S exit !ERRORLEVEL! - D:\rover_stations\%%S\free_space_test_log.txt
)
>> "%STATUS%" echo %DATE% %TIME% all done
