@echo off
rem D:\rover_blocks\_transfer\pf3c_v1p13.cmd (copy of scripts\dev\pf3; 8 Dec 2026, RPP 1.1.3.dev2, bundle b; Christian 12:15:
rem "we might need a pf3c or something that helps fix the z48 and z63 issues").
rem pf3c: the Mastcam-Z zoom joints again as a second pass of pf3, in a new folder.  The Navcam, Hazcam and 34 mm
rem results of pf3 are not touched and nothing is promoted.
rem   gauge      --zcam-seq-gauge sum_to_zero: each zoom's line goes through the observation-weighted mean of its
rem              sequences; a sequence of under 5 frames no longer sets the line (pf3: 48, 63 and 79 mm sat 600 to
rem              2,600 ppm below their own data).
rem   left out   Rose River Falls ZCAM08462 (sol 449) at 63 mm: its frames' vertical scale is off by 4 to 10 %%.
rem   blocks     as they stand now.  Artuby Ridge, Hans Amundsen Workspace and Hippo Pools are in the 63 mm joint and
rem              Hippo Pools in the 48 mm joint, as in pf3.  Cannery Passage (48 and 63 mm; bundle b) is taken when
rem              it is aligned: START THIS AFTER zcam_law_hold_v1p12.cmd HAS ENDED (its step 1 aligns Cannery).
rem   ratios     48, 79 and 100 mm keep the sol 121 ladder's high / low ratios: pf3's ladder stands, none is made.
rem   variants   four more 63 mm joints, tests only: prior_gauge (the pf3 gauge on the same frames), no_rockytop,
rem              slope_free (the left focus slope as fitted), rig_rotation (the rig translation held).
rem Out: D:\rover_blocks_f3\camera_analysis\pf3c  (zoom_summary.md first; report.md; Z0xx_held\report.md and
rem      zcam_efl_vs_focus.png per zoom).  The summary is copied to D:\code\RPP\Claude outputs.
rem Time: about 7 h (26, 48, 79, 100 mm minutes each; 63 mm 1 h and its four variants 1 h each; 110 mm 1 h).
rem It reads the blocks; do not align a Mastcam-Z block while it runs.  Stop: close the window; run it again to go on.
rem   D:\rover_blocks\_transfer\pf3c_v1p13.cmd dry      the commands only, nothing run
setlocal EnableDelayedExpansion
set "T=D:\rover_blocks\_transfer"
set "CODE=D:\code\RPP_pf3c"
set "ROOT=D:\rover_blocks_f3"
set "PF3=%ROOT%\camera_analysis\pf3"
set "OUT=%ROOT%\camera_analysis\pf3c"
set "STATUS=%T%\pf3c_status.txt"
set "DRY="
if /i "%~1"=="dry" set "DRY=--dry-run"
title pf3c zoom joints
>> "%STATUS%" echo %DATE% %TIME% started %DRY%

set "NB="
for /f "delims=" %%b in ('dir /b /a-d /o-d "%T%\rpp_v1p13_*.bundle" 2^>nul') do if not defined NB set "NB=%%b"
if not defined NB ( >> "%STATUS%" echo %DATE% %TIME% FAILED: no rpp_v1p13_*.bundle in %T% & echo no rpp_v1p13_*.bundle in %T% & pause & exit /b 2 )
if not exist "%CODE%\.git" git clone -q D:\code\RPP "%CODE%"
if not exist "%CODE%\.git" ( >> "%STATUS%" echo %DATE% %TIME% FAILED: could not clone D:\code\RPP to %CODE% & pause & exit /b 2 )
git -C "%CODE%" fetch -q "%T%\%NB%" +v1p13:refs/remotes/bundle/v1p13
if errorlevel 1 ( >> "%STATUS%" echo %DATE% %TIME% FAILED: fetch of %NB% & echo fetch of %NB% failed & pause & exit /b 2 )
git -C "%CODE%" checkout -q -f -B v1p13 refs/remotes/bundle/v1p13
for /f %%h in ('git -C "%CODE%" rev-parse --short HEAD') do set "HEAD=%%h"
>> "%STATUS%" echo %DATE% %TIME% code %NB% (%HEAD%)
call "%CODE%\scripts\windows\rpp_env.bat"
set "PYTHONPATH=%CODE%\src"
python -c "from rpp_studies.calibration import pf3; assert 'no_rockytop' in pf3.ZOOM_VARIANTS" || ( >> "%STATUS%" echo %DATE% %TIME% FAILED: %NB% has no pf3c code & echo %NB% has no pf3c code & pause & exit /b 2 )
if not exist "%PF3%\pf3_status.json" ( >> "%STATUS%" echo %DATE% %TIME% FAILED: no pf3 run in %PF3% & echo no pf3 run in %PF3% & pause & exit /b 2 )
if not exist "%OUT%" mkdir "%OUT%"

python -m rpp_studies.calibration.pf3 --root %ROOT% --out "%OUT%" --pass2-of "%PF3%" --pass2-steps zooms report ^
  --cmods-from %ROOT%\cmods_freeze3 --rpp-src "%CODE%\src" --no-wait --tests none ^
  --zooms 26 48 63 79 100 110 --scale-test-zooms ^
  --zcam-seq-gauge sum_to_zero --zcam-leave-out "63:rose_river_falls:*ZCAM08462*" ^
  --zoom-variants prior_gauge no_rockytop slope_free rig_rotation %DRY%
set "RC=%errorlevel%"
>> "%STATUS%" echo %DATE% %TIME% exit %RC%: %OUT%\zoom_summary.md
if not exist "D:\code\RPP\Claude outputs" mkdir "D:\code\RPP\Claude outputs"
copy /y "%OUT%\zoom_summary.md" "D:\code\RPP\Claude outputs\pf3c_zoom_summary_20261208.md" >nul 2>&1
echo.
echo exit %RC% - %OUT%\zoom_summary.md and pf3_log.txt
pause
endlocal
exit /b %RC%
