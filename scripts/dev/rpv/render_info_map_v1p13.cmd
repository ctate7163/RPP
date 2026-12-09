@echo off
rem D:\rover_blocks\_transfer\render_info_map_v1p13.cmd (9 Dec 2026; Christian 08:47: "The rpv info map image should be
rem rendered from the full res dtms just like the make_maps. Render that base figure for rpv and save it for use").
rem Draws the viewer's info map on the full-resolution HiRISE DTMs (found as make_maps finds them) into
rem D:\rover_blocks_f3\dem\ods_info_map, where every station publish takes it from; a copy goes to
rem D:\code\RPP\Claude outputs\rpv_info_map_dtm.png.  4096 px wide.  Run it in a window of its own (minutes; reads the DTMs).
rem It changes no station; the map reaches the viewer with the next station published.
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
call "%CODE%\scripts\windows\m20_dem_env.bat"
set "M20_ODS_MAP_PX=4096"
set "STATUS=%T%\render_info_map_status.txt"
python "%T%\render_info_map.py" --root D:\rover_blocks_f3 > "%T%\render_info_map_log.txt" 2>&1
set "RC=%ERRORLEVEL%"
>> "%STATUS%" echo %DATE% %TIME% exit %RC% - %T%\render_info_map_log.txt
type "%T%\render_info_map_log.txt"
pause
