@echo off
rem D:\rover_blocks\_transfer\law_hold_rerun_v1p13.cmd (copy of scripts\dev\pf3; 8 Dec 2026, runs on bundle e or later).
rem Reruns the two steps of zcam_law_hold_v1p12.cmd that did not test what they were meant to:
rem   1  the 63 mm joint with every frame held at its state's pf3 law (--zcam-law-hold).  On 8 Dec it ended with exit 3
rem      and no error in its log (on Windows exit 3 is a crash of the solver library); this time the console output is
rem      kept in held_console.txt, so a crash says why.  -> camera_analysis\zcam63_law_hold_20261208\held_v1p13
rem   2  the comparison free / held / weighted -> ...\zcam63_law_hold_20261208\compare_v1p13\report.md
rem   3  the 48 mm joint, weighted gauge, high/low ratio really free (on 8 Dec the ratio was held at the 34 mm model's,
rem      1.0084 / 1.0089, by ztied.RATIO_AT_34MM; here it is emptied before the joint runs, as the option
rem      --zcam-ratio-free of bundle f does) -> camera_analysis\zcam48_weighted_ratio_free_20261208
rem Each step is skipped when its result is there.  Writes new folders only; promotes nothing.  About 2 hours.
rem Status: D:\rover_blocks\_transfer\law_hold_rerun_status.txt (times are when a step ended)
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
set "CA=%ROOT%\camera_analysis"
set "O63=%CA%\zcam63_law_hold_20261208"
set "O48=%CA%\zcam48_weighted_ratio_free_20261208"
set "G=zcam34_joint,zcam_consensus"
set "STATUS=%T%\law_hold_rerun_status.txt"
>> "%STATUS%" echo %DATE% %TIME% started %NB% (%HEAD%)
python -c "import rpp.deck_block" || ( echo %NB% is older than bundle e & >> "%STATUS%" echo FAILED: %NB% older than bundle e & exit /b 2 )
set "RPP_CMODS=%CA%\pf3\final"
if exist "%O63%\held_v1p13\zcam_joint.json" goto compare
title law hold rerun: 63 mm held
python -m rpp --log "%O63%\held_v1p13_log.txt" calib zcam --zoom 63 --group %G% --root "%ROOT%" --no-promote --wait-h 0 --no-diagnostics --no-k-tests --zcam-law-hold --out "%O63%\held_v1p13" > "%O63%\held_v1p13_console.txt" 2>&1
set "RC=%ERRORLEVEL%"
>> "%STATUS%" echo %DATE% %TIME% step 1 held exit %RC% - console %O63%\held_v1p13_console.txt
:compare
if exist "%O63%\held_v1p13\zcam_joint.json" (
  python scripts\dev\pf3\zcam_law_hold_compare.py --free "%O63%\free" --held "%O63%\held_v1p13" --weighted "%O63%\weighted" --out "%O63%\compare_v1p13" > "%O63%\compare_v1p13_log.txt" 2>&1
  >> "%STATUS%" echo !DATE! !TIME! step 2 compare exit !ERRORLEVEL!
  if not exist "D:\code\RPP\Claude outputs" mkdir "D:\code\RPP\Claude outputs"
  copy /y "%O63%\compare_v1p13\report.md" "D:\code\RPP\Claude outputs\zcam63_law_hold_20261208.md" >nul 2>&1
) else (
  >> "%STATUS%" echo step 2 compare skipped: no held result
)
if exist "%O48%\zcam_joint.json" goto done
title law hold rerun: 48 mm ratio free
set "RPP_ZCAM_LADDER=none"
python -c "import sys; import rpp_studies.calibration.ztied as Z; Z.RATIO_AT_34MM = (); from rpp_studies.calibration.cli import main; sys.exit(main())" --log "%O48%_log.txt" calib zcam --zoom 48 --group %G% --root "%ROOT%" --no-promote --wait-h 0 --no-k-tests --zcam-seq-gauge weighted --out "%O48%" > "%O48%_console.txt" 2>&1
set "RC=%ERRORLEVEL%"
>> "%STATUS%" echo %DATE% %TIME% step 3 48 mm ratio free exit %RC%
:done
set "RPP_CMODS="
set "RPP_ZCAM_LADDER="
>> "%STATUS%" echo %DATE% %TIME% all done
echo done - %STATUS%
