@echo off
rem D:\rover_blocks\_transfer\align_cannery_rose_river_v1p13.cmd (copy of scripts\dev\pf3; 8 Dec 2026, RPP 1.1.3.dev3,
rem bundle c).  Two Navcam + Mastcam-Z blocks aligned again in D:\rover_blocks_f3, as the other zoom-joint blocks
rem (cmods_freeze3, the v5.2 mask file), so that pf3c reads them in their new form:
rem   cannery_passage   with sols 427 and 646 (Christian, 8 Dec: "nearby waypoints to add more baseline"); about 2 h
rem   rose_river_falls  with 449:ZCAM03368 in the low state (the shipped low list, 8 Dec); about 2 h
rem START AFTER zcam_law_hold_v1p12.cmd HAS ENDED (it reads Cannery Passage) AND BEFORE pf3c_v1p13.cmd.
rem Without this run pf3c takes Cannery Passage as the law-hold run aligned it (sols 543-552) and Rose River Falls
rem with ZCAM03368 as a high-state sequence of three frames (on its prior alone under the new gauge).
rem Status: D:\rover_blocks\_transfer\align_cannery_rose_river_status.txt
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
call "%CODE%\scripts\windows\rpp_env.bat"
set "PYTHONPATH=%CODE%\src"
cd /d "%CODE%"
set "ROOT=D:\rover_blocks_f3"
set "STATUS=%T%\align_cannery_rose_river_status.txt"
>> "%STATUS%" echo %DATE% %TIME% started %NB% (%HEAD%)
python -c "from rpp.waypoints.sites import load_site_table as L; assert L()['sites']['cannery_passage']['sols'][1] == [427, 427]" || ( echo %NB% is older than bundle c & pause & exit /b 2 )
set "RPP_CMODS=D:\rover_blocks_f3\cmods_freeze3"
title align Cannery Passage and Rose River Falls
for %%s in (cannery_passage rose_river_falls) do (
  echo aligning %%s - about 2 hours
  python scripts\run_sites.py --root "%ROOT%" --source pds --zcam --sites %%s --set mask_checkpoint=D:\code\RPP\checkpoints\convnext_tiny_s4_seg_20261118_v5p2_2.pt > "%ROOT%\camera_analysis\align_%%s_20261208c_log.txt" 2>&1
  >> "%STATUS%" echo %DATE% %TIME% %%s exit !ERRORLEVEL! - %ROOT%\camera_analysis\align_%%s_20261208c_log.txt
)
echo done - %STATUS%
type "%STATUS%"
pause
