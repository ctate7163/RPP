@echo off
rem D:\rover_blocks\_transfer\zcam_law_hold_v1p12.cmd (copy of scripts\dev\pf3; 8 Dec 2026, z119).  Christian 12:30: "can we run
rem a test where we hold the z63 images at the law values and see if the bundle adjustment can absorb it without
rem significantly increasing error?"; 12:34: "let's add cannery pass and hippo pools zcam for z48. cannery pass sol 544 to
rem 552 also has z63."  Each step is skipped when its result is there, so the file can be run again after a stop.
rem   1  Cannery Passage aligned (Navcam + Mastcam-Z, cmods_freeze3 like the other zoom-joint blocks; about 2 h)
rem      Hippo Pools is already in the 48 mm joint (ZCAM10046, ZCAM10053) and the 63 mm joint: nothing to do.
rem   2  repeat-frame states on Cannery Passage (minutes) -> camera_analysis\zcam_repeat_scale_cannery
rem   3  the 63 mm joint three ways on the same blocks, from the pf3 final models, no diagnostics (about 40 min each):
rem        free      as pf3 (sequence offsets free, prior gauge)
rem        held      --zcam-law-hold: every frame at its state's pf3 law, offsets 0; poses, points and rig adjust
rem        weighted  --zcam-seq-gauge weighted (the gauge fix)
rem      then the comparison -> camera_analysis\zcam63_law_hold_20261208\compare\report.md
rem   4  the 48 mm joint with the weighted gauge and the high/low ratio free (no Seitah ladder hold), Cannery and Hippo
rem      Pools in -> camera_analysis\zcam48_weighted_free_ratio_20261208
rem Writes new folders only; promotes nothing.  Status: D:\rover_blocks\_transfer\zcam_law_hold_status.txt
setlocal EnableDelayedExpansion
set "T=D:\rover_blocks\_transfer"
set "CODE=D:\code\RPP_tests"
set "ROOT=D:\rover_blocks_f3"
set "CA=D:\rover_blocks_f3\camera_analysis"
set "FIN=D:\rover_blocks_f3\camera_analysis\pf3\final"
set "STATUS=%T%\zcam_law_hold_status.txt"
set "O63=%CA%\zcam63_law_hold_20261208"
set "O48=%CA%\zcam48_weighted_free_ratio_20261208"
set "G=zcam34_joint,zcam_consensus"
>> "%STATUS%" echo %DATE% %TIME% started
set "NB="
for /f "delims=" %%b in ('dir /b /a-d /o-d "%T%\ods_rpp_v1p10_*.bundle" 2^>nul') do if not defined NB set "NB=%%b"
if not exist "%CODE%\.git" git clone -q D:\code\RPP "%CODE%"
git -C "%CODE%" fetch -q "%T%\%NB%" +v1p10:refs/remotes/bundle/v1p10
git -C "%CODE%" checkout -q -f -B v1p10 refs/remotes/bundle/v1p10
if not exist "%CODE%\scripts\dev\pf3\zcam_law_hold_compare.py" ( echo %NB% is older than z119 & >> "%STATUS%" echo %DATE% %TIME% FAILED: %NB% older than z119 & pause & exit /b 2 )
call "%CODE%\scripts\windows\rpp_env.bat"
set "PYTHONPATH=%CODE%\src"
cd /d "%CODE%"
if not exist "%O63%" mkdir "%O63%"

rem ---- 1  Cannery Passage
set "CAN="
for /d %%d in ("%ROOT%\mars2020_sol_*_cannery_passage*") do if exist "%%d\colmap\project.json" set "CAN=%%d"
if not defined CAN (
  echo step 1: aligning Cannery Passage - about 2 hours
  set "RPP_CMODS=D:\rover_blocks_f3\cmods_freeze3"
  python scripts\run_sites.py --root "%ROOT%" --source pds --zcam --sites cannery_passage --set mask_checkpoint=D:\code\RPP\checkpoints\convnext_tiny_s4_seg_20261118_v5p2_2.pt > "%CA%\align_cannery_passage_20261208_log.txt" 2>&1
  >> "%STATUS%" echo %DATE% %TIME% step 1 exit !ERRORLEVEL!
  set "RPP_CMODS="
  for /d %%d in ("%ROOT%\mars2020_sol_*_cannery_passage*") do if exist "%%d\colmap\project.json" set "CAN=%%d"
)
if defined CAN ( >> "%STATUS%" echo %DATE% %TIME% Cannery Passage block: !CAN! ) else ( >> "%STATUS%" echo %DATE% %TIME% Cannery Passage NOT aligned - the joints run without it )

rem ---- 2  repeat-frame states on Cannery Passage
if defined CAN if not exist "%CA%\zcam_repeat_scale_cannery\report.md" (
  python scripts\dev\pf3\zcam_repeat_scale.py --root "%ROOT%" --found "%ROOT%\zcam_low_backlash_found.csv" --pf3 "%CA%\pf3" --out "%CA%\zcam_repeat_scale_cannery" --blocks cannery_passage > "%CA%\zcam_repeat_scale_cannery_log.txt" 2>&1
  >> "%STATUS%" echo %DATE% %TIME% step 2 exit !ERRORLEVEL!
)

rem ---- 3  the 63 mm joint: free, held, weighted
set "RPP_CMODS=%FIN%"
if not exist "%O63%\free\zcam_joint.json" (
  echo step 3a: 63 mm joint, offsets free
  python -m rpp --log "%O63%\free_log.txt" calib zcam --zoom 63 --group %G% --root "%ROOT%" --no-promote --wait-h 0 --no-diagnostics --no-k-tests --out "%O63%\free"
  >> "%STATUS%" echo %DATE% %TIME% step 3a free exit !ERRORLEVEL!
)
if not exist "%O63%\held\zcam_joint.json" (
  echo step 3b: 63 mm joint, every frame held at its state's law
  python -m rpp --log "%O63%\held_log.txt" calib zcam --zoom 63 --group %G% --root "%ROOT%" --no-promote --wait-h 0 --no-diagnostics --no-k-tests --zcam-law-hold --out "%O63%\held"
  >> "%STATUS%" echo %DATE% %TIME% step 3b held exit !ERRORLEVEL!
)
if not exist "%O63%\weighted\zcam_joint.json" (
  echo step 3c: 63 mm joint, weighted gauge
  python -m rpp --log "%O63%\weighted_log.txt" calib zcam --zoom 63 --group %G% --root "%ROOT%" --no-promote --wait-h 0 --no-diagnostics --no-k-tests --zcam-seq-gauge weighted --out "%O63%\weighted"
  >> "%STATUS%" echo %DATE% %TIME% step 3c weighted exit !ERRORLEVEL!
)
python scripts\dev\pf3\zcam_law_hold_compare.py --free "%O63%\free" --held "%O63%\held" --weighted "%O63%\weighted" --out "%O63%\compare" > "%O63%\compare_log.txt" 2>&1
>> "%STATUS%" echo %DATE% %TIME% step 3 compare exit !ERRORLEVEL!

rem ---- 4  the 48 mm joint, weighted gauge, ratio free
if not exist "%O48%\zcam_joint.json" (
  echo step 4: 48 mm joint, weighted gauge, high/low ratio free
  set "RPP_ZCAM_LADDER=none"
  python -m rpp --log "%O48%_log.txt" calib zcam --zoom 48 --group %G% --root "%ROOT%" --no-promote --wait-h 0 --no-k-tests --zcam-seq-gauge weighted --out "%O48%"
  >> "%STATUS%" echo %DATE% %TIME% step 4 exit !ERRORLEVEL!
  set "RPP_ZCAM_LADDER="
)
set "RPP_CMODS="
if not exist "D:\code\RPP\Claude outputs" mkdir "D:\code\RPP\Claude outputs"
copy /y "%O63%\compare\report.md" "D:\code\RPP\Claude outputs\zcam63_law_hold_20261208.md" >nul 2>&1
copy /y "%CA%\zcam_repeat_scale_cannery\report.md" "D:\code\RPP\Claude outputs\zcam_repeat_scale_cannery_20261208.md" >nul 2>&1
>> "%STATUS%" echo %DATE% %TIME% all done
echo done - %STATUS%
pause
endlocal
