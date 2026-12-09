@echo off
rem D:\rover_blocks\_transfer\promote_z100_v1p13.cmd (9 Dec 2026; Christian 08:58: "promote pf3c's 100 mm joint model").
rem Puts pf3c's 100 mm model (camera_analysis\pf3c\Z100_held\M2020_ZCAM100_focus_model.json) into the camera models in
rem use on this PC (the folder rpp_cmods.txt names) with "rpp cmods promote": a dry run first, then the copy, with the
rem note in that folder's CHANGES.md.  The package ships the same file from bundle g on.
rem Effect: the models' fingerprint changes, so the run key of every block changes - a block is aligned again only
rem when it is next run.  Stations made from here on record the new fingerprint.  pf3 (paper 2) is not touched: its
rem launchers pin cmods_freeze3.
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
set "Z=D:\rover_blocks_f3\camera_analysis\pf3c\Z100_held"
python -m rpp cmods promote "%Z%\M2020_ZCAM100_focus_model.json" --dry-run --note "pf3c 100 mm joint (8 Dec 2026): first model, 5 blocks, no uncertainty (Christian, 9 Dec)" || ( echo the dry run failed - nothing copied & pause & exit /b 1 )
echo.
echo the dry run above - promote now?  (close the window to stop)
pause
python -m rpp cmods promote "%Z%\M2020_ZCAM100_focus_model.json" --note "pf3c 100 mm joint (8 Dec 2026): first model, 5 blocks, no uncertainty (Christian, 9 Dec)"
python -m rpp cmods list
pause
