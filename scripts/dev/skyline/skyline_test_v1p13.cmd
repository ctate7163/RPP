@echo off
rem D:\rover_blocks\_transfer\skyline_test_v1p13.cmd (10 Dec 2026, RPP 1.1.3.dev12, bundle n).
rem Christian 12:59 (Sol2022, az 120-150): "the skyline still has a double appearance. How do correct this?"
rem The fix is in the render (rpp.ibr.sky_model.restore, GAIN), so a panorama has to be rendered again to show it:
rem   1  D:\rover_stations\Sol2022 copied to D:\rover_stations_test\skyline\Sol2022 (no videos) - the published one
rem      is only read and stays the "before"
rem   2  the panoramas of the copy rendered again (rpp single-sites Sol2022 --steps ods --force --no-station-mesh
rem      --no-upload): about 25-45 min; the meshes and depth maps of the copy are used as they are
rem Nothing is published.  Claude then compares ...\skyline\Sol2022\Sol2022_ods_left_16.png with the published one.
rem The code: _transfer\direct_test\rpp_v1p13_20261210n.bundle in its own checkout (D:\code\RPP_sky).
rem   skyline_test_v1p13.cmd Sol0477 Sol0086      other stations
setlocal EnableDelayedExpansion
set "T=D:\rover_blocks\_transfer"
set "CODE=D:\code\RPP_sky"
set "B=%T%\direct_test\rpp_v1p13_20261210n.bundle"
set "SRC=D:\rover_stations"
set "DST=D:\rover_stations_test\skyline"
set "STATUS=%T%\skyline_test_status.txt"
set "ST=Sol2022"
if not "%~1"=="" set "ST=%*"
title skyline test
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
cd /d "%CODE%"
if not exist "%DST%" mkdir "%DST%"
for %%s in (%ST%) do (
  >> "%STATUS%" echo !DATE! !TIME! copying %%s
  robocopy "%SRC%\%%s" "%DST%\%%s" /E /XF *.mp4 /NFL /NDL /NJH /NJS /NP >nul
  if errorlevel 8 ( >> "%STATUS%" echo !DATE! !TIME! FAILED: the copy of %%s & exit /b 2 )
)
>> "%STATUS%" echo %DATE% %TIME% the panoramas
python -m rpp --log "%DST%\skyline_test_log.txt" single-sites %ST% --out "%DST%" --steps ods --force --no-station-mesh --no-upload --block-cameras NF
set "RC=%ERRORLEVEL%"
>> "%STATUS%" echo %DATE% %TIME% the panoramas: exit %RC% - %DST%\skyline_test_log.txt
exit /b %RC%
