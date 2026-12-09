@echo off
rem D:\rover_blocks\_transfer\xatlas_vanzyl_v1p13.cmd (9 Dec 2026; Christian 09:14: "please make a xatlas version of van zyl.
rem I like the four merge suggestions").
rem Van Zyl's (Sol0052) rover part made again with the xatlas layout, beside the published one - nothing published:
rem   1  D:\rover_stations\Sol0052\with_rover copied to D:\rover_stations_test\Sol0052_xatlas\with_rover
rem   2  the model step only (--station-mesh-only) on that copy, RPP_ROVER_LAYOUT=xatlas: the rover indexed, unwrapped
rem      by xatlas, charts merged, packed with rotation and a 4-texel gutter, tiny charts at half density
rem   3  written: ...\Sol0052_xatlas\with_rover\Sol0052_rover_station_mesh_rover.* (and the .glb), its record's
rem      "xatlas" entry; Claude renders the two rovers side by side from it
rem The code: bundle h in its own checkout (D:\code\RPP_xatlas) with station_mesh.py from _transfer\xatlas_test laid
rem over it - not a bundle, so the RPV run does not remake every station's full 3D model for a test.  About 10-20 min.
setlocal EnableDelayedExpansion
set "T=D:\rover_blocks\_transfer"
set "CODE=D:\code\RPP_xatlas"
set "SRC=D:\rover_stations\Sol0052\with_rover"
set "DST=D:\rover_stations_test\Sol0052_xatlas\with_rover"
set "STATUS=%T%\xatlas_vanzyl_status.txt"
set "NB="
for /f "delims=" %%b in ('dir /b /a-d /o-d "%T%\rpp_v1p13_*.bundle" 2^>nul') do if not defined NB set "NB=%%b"
if not exist "%CODE%\.git" git clone -q D:\code\RPP "%CODE%"
git -C "%CODE%" fetch -q "%T%\%NB%" +v1p13:refs/remotes/bundle/v1p13 || ( echo fetch failed & exit /b 2 )
git -C "%CODE%" checkout -q -f -B v1p13 refs/remotes/bundle/v1p13
copy /y "%T%\xatlas_test\station_mesh.py" "%CODE%\src\rpp\ibr\station_mesh.py" >nul || ( echo no %T%\xatlas_test\station_mesh.py & exit /b 2 )
for %%F in (rpp_python.txt rpp_pds.txt rpp_scapes.txt rpp_cmods.txt) do if exist "D:\code\RPP\scripts\windows\%%F" copy /y "D:\code\RPP\scripts\windows\%%F" "%CODE%\scripts\windows\%%F" >nul
call "%CODE%\scripts\windows\rpp_env.bat"
set "PYTHONPATH=%CODE%\src"
set "RPP_HOME=%CODE%"
cd /d "%CODE%"
python -c "import xatlas" || ( echo xatlas is not installed in this Python & >> "%STATUS%" echo FAILED: no xatlas & exit /b 2 )
>> "%STATUS%" echo %DATE% %TIME% copying %SRC%
robocopy "%SRC%" "%DST%" /E /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 ( echo the copy failed & >> "%STATUS%" echo FAILED: the copy & exit /b 2 )
set "RPP_ROVER_LAYOUT=xatlas"
>> "%STATUS%" echo %DATE% %TIME% the rover part with xatlas
python -m rpp --log "%DST%\xatlas_test_log.txt" ods D:\rover_blocks_f3\mars2020_sol_0049_van_zyl_overlook --station 3_2046 --rover --out "%DST%" --context-images NLF_0052_0671561864_884RAD_N0032016NCAM00301_0A0295J01.png NRF_0052_0671561864_884RAD_N0032016NCAM00301_0A0295J01.png --tone-levels D:\rover_stations\Sol0052\tone_levels.json --prefix Sol0052_rover --site-name "Van Zyl Overlook" --bits 16 --fill-cameras FR --station-mesh-only
set "RC=%ERRORLEVEL%"
>> "%STATUS%" echo %DATE% %TIME% exit %RC% - %DST%\xatlas_test_log.txt
echo exit %RC%
pause
