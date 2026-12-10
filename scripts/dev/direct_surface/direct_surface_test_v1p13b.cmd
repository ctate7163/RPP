@echo off
rem D:\rover_blocks\_transfer\direct_surface_test_v1p13b.cmd (10 Dec 2026, RPP 1.1.3.dev11).
rem Christian 12:12: "do not build surface as a height map ... make direct decimation of the block mesh the new
rem full-3D surface.  Decimate distant terrain more than close to the station's prime pivot."
rem The full 3D model of four stations made again from the block mesh decimated directly, beside the published ones -
rem nothing published, D:\rover_stations only read:
rem   1  D:\rover_stations\<station> copied to D:\rover_stations_test\direct\<station> (no videos)
rem   2  the copy's terrain checked against its block mesh: _checks\before.json (the height-map terrain)
rem   3  the model step only (rpp single-sites --station-mesh-only --no-upload) on the copies
rem   4  checked again: _checks\after.json, and _checks\summary.txt (before -> after)
rem The code: _transfer\direct_test\rpp_v1p13_20261210m.bundle in its own checkout (D:\code\RPP_direct).  The bundle is
rem NOT in _transfer itself, so no other run takes it before this test is looked at.  About 1-2 h (not measured).
rem   direct_surface_test_v1p13b.cmd Sol1454          only these stations
setlocal EnableDelayedExpansion
set "T=D:\rover_blocks\_transfer"
set "CODE=D:\code\RPP_direct"
set "B=%T%\direct_test\rpp_v1p13_20261210m.bundle"
set "SRC=D:\rover_stations"
set "DST=D:\rover_stations_test\direct"
set "STATUS=%T%\direct_surface_status.txt"
set "ST=Sol1454 Sol0073 Sol0086 Sol2022"
if not "%~1"=="" set "ST=%*"
title direct surface test
>> "%STATUS%" echo %DATE% %TIME% started: %ST%
if not exist "%B%" ( >> "%STATUS%" echo %DATE% %TIME% FAILED: no %B% & exit /b 2 )
if not exist "%CODE%\.git" git clone -q D:\code\RPP "%CODE%"
git -C "%CODE%" fetch -q "%T%\rpp_v1p13_20261209i.bundle" +v1p13:refs/remotes/bundle/v1p13i 2>nul
git -C "%CODE%" fetch -q "%B%" +v1p13:refs/remotes/bundle/v1p13 || ( >> "%STATUS%" echo %DATE% %TIME% FAILED: fetch & exit /b 2 )
git -C "%CODE%" checkout -q -f -B v1p13 refs/remotes/bundle/v1p13
for /f %%h in ('git -C "%CODE%" rev-parse --short HEAD') do >> "%STATUS%" echo %DATE% %TIME% code %%h
for %%F in (rpp_python.txt rpp_pds.txt rpp_scapes.txt rpp_cmods.txt) do if exist "D:\code\RPP\scripts\windows\%%F" copy /y "D:\code\RPP\scripts\windows\%%F" "%CODE%\scripts\windows\%%F" >nul
call "%CODE%\scripts\windows\rpp_env.bat"
set "PYTHONPATH=%CODE%\src"
set "RPP_HOME=%CODE%"
set "RPP_STATION_SURFACE=direct"
cd /d "%CODE%"
if not exist "%DST%" mkdir "%DST%"
for %%s in (%ST%) do (
  >> "%STATUS%" echo !DATE! !TIME! copying %%s
  robocopy "%SRC%\%%s" "%DST%\%%s" /E /XF *.mp4 /NFL /NDL /NJH /NJS /NP >nul
  if errorlevel 8 ( >> "%STATUS%" echo !DATE! !TIME! FAILED: the copy of %%s & exit /b 2 )
)
if not exist "%DST%\_checks\before.json" (
  >> "%STATUS%" echo %DATE% %TIME% the check before
  python "%T%\direct_surface_check.py" check "%DST%" before > "%DST%\check_before_log.txt" 2>&1
  >> "%STATUS%" echo !DATE! !TIME! the check before: exit !ERRORLEVEL!
)
>> "%STATUS%" echo %DATE% %TIME% the model step
python -m rpp --log "%DST%\direct_test_log.txt" single-sites %ST% --out "%DST%" --station-mesh-only --no-upload --block-cameras NF
set "RC=%ERRORLEVEL%"
>> "%STATUS%" echo %DATE% %TIME% the model step: exit %RC% - %DST%\direct_test_log.txt
python "%T%\direct_surface_check.py" check "%DST%" after > "%DST%\check_after_log.txt" 2>&1
>> "%STATUS%" echo %DATE% %TIME% the check after: exit %ERRORLEVEL%
python "%T%\direct_surface_check.py" summary "%DST%" > nul 2>&1
>> "%STATUS%" echo %DATE% %TIME% done - %DST%\_checks\summary.txt
exit /b %RC%
