@echo off
rem D:\rover_blocks\_transfer\align_rover_deck_v1p13.cmd (copy of scripts\dev\pf3; 8 Dec 2026, RPP 1.1.3.dev5, bundle e).
rem The rover-deck block (Christian, 8 Dec: "a rover deck block where we align zcam images of the rover deck with the
rem ncam and z34 frames ... this block should attempt to align them all at once"; "A core reason for the deck block is
rem to constrain zcam focus down to lower values"): site rover_deck of sites.json, block folder
rem D:\rover_blocks_f3\mars2020_sol_0009_rover_deck_zcam.
rem   world      the rover navigation frame (every station at the origin)
rem   frames     of sols 237, 368, 692, 965, 1155, 1178, 1357, 1932 and 9, 11, 12, 26, 51, 56, 107, 135, 166, 278, 298,
rem              364, 458, 480: every Navcam and Mastcam-Z frame that looks at the deck (by its label); at a station with
rem              Mastcam-Z above 34 mm on the deck, Navcam and 34 mm frames of the same ARM index only; on sols 692,
rem              1155 and 1932 the whole station, terrain frames too
rem   images     half brightness, no rover mask;  no pose-guided rematching
rem   models     the camera models in use on this PC (the promoted set), Mastcam-Z in the backlash state of the low
rem              lists (the shipped list and D:\rover_blocks_f3\zcam_low_backlash_found.csv)
rem   align_rover_deck_v1p13.cmd dry     the selection only: products per sol and camera, nothing processed (minutes)
rem   align_rover_deck_v1p13.cmd         the selection, then processing and alignment (hours; the first run of its kind)
rem Status: D:\rover_blocks\_transfer\align_rover_deck_status.txt; the selection: ...\align_rover_deck_selection.json
rem A sol with no product in D:\data\m2020 shows as missing in the dry run: fetch it first (rpp pds fetch).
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
set "ROOT=D:\rover_blocks_f3"
set "STATUS=%T%\align_rover_deck_status.txt"
>> "%STATUS%" echo %DATE% %TIME% started %NB% (%HEAD%) %1
python -c "import rpp.deck_block" || ( echo %NB% is older than bundle e & pause & exit /b 2 )
title rover deck block: selection
python scripts\dev\pf3\rover_deck_selection.py --root "%ROOT%" --out "%T%\align_rover_deck_selection.json"
if errorlevel 1 ( >> "%STATUS%" echo %DATE% %TIME% the selection FAILED & echo the selection failed & pause & exit /b 1 )
>> "%STATUS%" echo %DATE% %TIME% selection written: %T%\align_rover_deck_selection.json
if /i "%~1"=="dry" ( echo dry run: nothing processed & pause & exit /b 0 )
title rover deck block: aligning
python scripts\run_sites.py --root "%ROOT%" --source pds --zcam --sites rover_deck > "%ROOT%\camera_analysis\align_rover_deck_log.txt" 2>&1
set "RC=%ERRORLEVEL%"
>> "%STATUS%" echo %DATE% %TIME% alignment exit %RC% - %ROOT%\camera_analysis\align_rover_deck_log.txt
echo exit %RC% - %STATUS%
pause
exit /b %RC%
