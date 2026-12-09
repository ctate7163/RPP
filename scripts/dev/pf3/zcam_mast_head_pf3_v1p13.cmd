@echo off
rem D:\rover_blocks\_transfer\zcam_mast_head_pf3_v1p13.cmd (copy of scripts\dev\pf3; 8 Dec 2026, RPP 1.1.3.dev5, bundle e).
rem The Mastcam-Z cameras' mounts on the mast head, from the aligned blocks through pf3's mast chain, so that
rem "rpp cmod build" can pose Mastcam-Z frames from the mast's resolver angles (now: Navcam and Hazcam only).
rem   1. M2020_mast.json (chain and Hazcam mounts) from pf3\D6\eod_report.json  -> %T%\mast_pf3
rem   2. rpp_studies.calibration.zcam_mast_head on every aligned Mastcam-Z block of D:\rover_blocks_f3 (reads the
rem      blocks; figures and zcam_mast_head_pf3.json into %T%\mast_pf3)
rem   3. M2020_mast.json again, with the mounts  -> %T%\mast_pf3\M2020_mast.json (it goes into the next bundle)
rem Reads only; changes no block and no model in use.  About 10 to 30 minutes.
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
set "OUT=%T%\mast_pf3"
set "EOD=%ROOT%\camera_analysis\pf3\D6\eod_report.json"
set "LAB=%ROOT%\camera_analysis\rover_frame_labels.json"
if not exist "%OUT%" mkdir "%OUT%"
python scripts\dev\pf3\make_mast_file.py --eod "%EOD%" --labels "%LAB%" --out "%OUT%" --name "pf3 deck joint D6" || ( echo step 1 failed & pause & exit /b 1 )
python -m rpp_studies.calibration.zcam_mast_head --root "%ROOT%" --chain "%OUT%\deck_joint_mast_model_chain.json" --labels "%LAB%" --out "%OUT%" --tag pf3 > "%OUT%\zcam_mast_head_log.txt" 2>&1
if errorlevel 1 ( type "%OUT%\zcam_mast_head_log.txt" & echo step 2 failed & pause & exit /b 1 )
python scripts\dev\pf3\make_mast_file.py --eod "%EOD%" --labels "%LAB%" --out "%OUT%" --name "pf3 deck joint D6" --zcam-head "%OUT%\zcam_mast_head_pf3.json" || ( echo step 3 failed & pause & exit /b 1 )
echo done - %OUT%\M2020_mast.json
pause
