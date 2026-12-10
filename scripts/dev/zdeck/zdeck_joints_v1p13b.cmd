@echo off
rem D:\rover_blocks\_transfer\zdeck_joints_v1p13b.cmd (10 Dec 2026, RPP 1.1.3; replaces zdeck_joints_v1p13.cmd, which never ran).
rem Christian 08:34: "run the z34 joint to get a sharp focus law and absolute extrinsics. Then we can realign the block
rem using those improved parameters before running the joints on the other zooms."
rem   34        the 34 mm joint with the rover-deck block (pf3's settings and models: pf3\final)   ~7 h
rem   cmods     a model folder: the models in use (RPP_CMODS of rpp_env) with the 34 mm model of that joint
rem             -> camera_analysis\zdeck\cmods_z34deck.  Nothing is promoted; D:\scapes\cmods is not touched.
rem   realign   the rover-deck block aligned again with cmods_z34deck (its colmap\sparse and run_done.json kept
rem             first in colmap\before_z34deck)                                                      ~4 h
rem   48 63     the 48 and 63 mm joints with the realigned block (pf3c's settings and models)      ~1.5 h, ~5 h
rem   34base    the 34 mm joint without the deck block, on the blocks as they stand now: what the deck changes  ~6 h
rem A step is skipped when its output is there; a step after a failed one is not run.  Stop: close the window.
rem   zdeck_joints_v1p13b.cmd 34 cmods        only these steps
setlocal EnableDelayedExpansion
set "T=D:\rover_blocks\_transfer"
set "CODE=D:\code\RPP_zdeck"
set "ROOT=D:\rover_blocks_f3"
set "OUT=%ROOT%\camera_analysis\zdeck"
set "BLK=%ROOT%\mars2020_sol_0009_rover_deck_zcam"
set "STATUS=%T%\zdeck_status.txt"
set "ZG=zcam34_joint,zcam_consensus"
set "STEPS=34 cmods realign 48 63 34base"
if not "%~1"=="" set "STEPS=%*"
title zoom joints with the rover deck
>> "%STATUS%" echo %DATE% %TIME% started: %STEPS%
set "NB="
for /f "delims=" %%b in ('dir /b /a-d /o-d "%T%\rpp_v1p13_*.bundle" 2^>nul') do if not defined NB set "NB=%%b"
if not defined NB ( >> "%STATUS%" echo %DATE% %TIME% FAILED: no bundle & pause & exit /b 2 )
if not exist "%CODE%\.git" git clone -q D:\code\RPP "%CODE%"
git -C "%CODE%" fetch -q "%T%\%NB%" +v1p13:refs/remotes/bundle/v1p13 || ( >> "%STATUS%" echo %DATE% %TIME% FAILED: fetch %NB% & pause & exit /b 2 )
git -C "%CODE%" checkout -q -f -B v1p13 refs/remotes/bundle/v1p13
for /f %%h in ('git -C "%CODE%" rev-parse --short HEAD') do set "HEAD=%%h"
>> "%STATUS%" echo %DATE% %TIME% code %NB% (%HEAD%)
for %%F in (rpp_python.txt rpp_pds.txt rpp_scapes.txt rpp_cmods.txt) do if exist "D:\code\RPP\scripts\windows\%%F" copy /y "D:\code\RPP\scripts\windows\%%F" "%CODE%\scripts\windows\%%F" >nul
call "%CODE%\scripts\windows\rpp_env.bat"
set "INUSE=%RPP_CMODS%"
set "PYTHONPATH=%CODE%\src"
set "RPP_HOME=%CODE%"
if not exist "%OUT%" mkdir "%OUT%"
copy /y "%T%\zdeck_prep.py" "%OUT%\zdeck_prep.py" >nul
python "%OUT%\zdeck_prep.py" sites "%OUT%" || ( >> "%STATUS%" echo %DATE% %TIME% FAILED: sites file & pause & exit /b 2 )
set "SF=%OUT%\sites_deck.json"
set "BAD="
for %%s in (%STEPS%) do if not defined BAD call :one %%s
if defined BAD ( >> "%STATUS%" echo %DATE% %TIME% stopped after %BAD% failed ) else ( >> "%STATUS%" echo %DATE% %TIME% all done - %OUT% )
echo done - %STATUS%
pause
exit /b 0

:one
set "S=%~1"
if "%S%"=="cmods" goto cmods
if "%S%"=="realign" goto realign
set "Z=%S:base=%"
set "GAUGE="
set "LOARG="
set "LO="
set "CM=%ROOT%\camera_analysis\pf3c\final"
if "%Z%"=="34" set "CM=%ROOT%\camera_analysis\pf3\final"
if not "%Z%"=="34" set "GAUGE=--zcam-seq-gauge sum_to_zero"
if "%Z%"=="63" set "LO=rose_river_falls:*ZCAM08462*"
if defined LO set "LOARG=--zcam-leave-out %LO%"
if "%S%"=="34base" ( set "G=%ZG%" & set "D=%OUT%\Z034_base" ) else ( set "G=%ZG%,deck_zjoint" & set "D=%OUT%\Z0%Z%_deck" )
if exist "%D%\zcam_joint.json" ( >> "%STATUS%" echo %DATE% %TIME% %S%: done before - skipped & exit /b 0 )
if not "%S%"=="34base" (
  python "%OUT%\zdeck_prep.py" check %Z% %G% "%SF%" %ROOT% %LO% > "%OUT%\check_%S%.txt" 2>&1
  if errorlevel 1 ( >> "%STATUS%" echo %DATE% %TIME% %S%: rover_deck not taken - see %OUT%\check_%S%.txt & set "BAD=%S%" & exit /b 0 )
)
>> "%STATUS%" echo %DATE% %TIME% %S%: start (%D%)
set "RPP_CMODS=%CM%"
python -m rpp_studies.calibration calib zcam --zoom %Z% --group %G% --sites-file "%SF%" --root %ROOT% --no-promote --wait-h 0 --out "%D%" %GAUGE% %LOARG% > "%OUT%\zcam%S%.log" 2>&1
set "RC=!errorlevel!"
set "RPP_CMODS=%INUSE%"
>> "%STATUS%" echo %DATE% %TIME% %S%: exit !RC! - %D%\report.md
if not "!RC!"=="0" set "BAD=%S%"
exit /b 0

:cmods
set "CMD=%OUT%\cmods_z34deck"
if exist "%CMD%\made.txt" ( >> "%STATUS%" echo %DATE% %TIME% cmods: done before - skipped & exit /b 0 )
set "CAND="
for /f "delims=" %%f in ('dir /b /s "%OUT%\Z034_deck\M2020_ZCAM034_focus_model.json" 2^>nul') do if not defined CAND set "CAND=%%f"
if not defined CAND ( >> "%STATUS%" echo %DATE% %TIME% cmods: no 34 mm model in %OUT%\Z034_deck & set "BAD=cmods" & exit /b 0 )
if not exist "%CMD%" mkdir "%CMD%"
copy /y "%INUSE%\M2020_*.json" "%CMD%\" >nul
copy /y "%CAND%" "%CMD%\M2020_ZCAM034_focus_model.json" >nul
> "%CMD%\made.txt" echo models in use %INUSE% with the 34 mm model %CAND%
>> "%STATUS%" echo %DATE% %TIME% cmods: %CMD% (in use + %CAND%)
exit /b 0

:realign
set "CMD=%OUT%\cmods_z34deck"
if not exist "%CMD%\made.txt" ( >> "%STATUS%" echo %DATE% %TIME% realign: no %CMD% & set "BAD=realign" & exit /b 0 )
if exist "%OUT%\realigned.txt" ( >> "%STATUS%" echo %DATE% %TIME% realign: done before - skipped & exit /b 0 )
if not exist "%BLK%\colmap\before_z34deck\run_done.json" (
  robocopy "%BLK%\colmap\sparse" "%BLK%\colmap\before_z34deck\sparse" /e /njh /njs /nfl /ndl >nul
  copy /y "%BLK%\colmap\run_done.json" "%BLK%\colmap\before_z34deck\run_done.json" >nul
  copy /y "%BLK%\colmap\health\health.md" "%BLK%\colmap\before_z34deck\health.md" >nul
)
>> "%STATUS%" echo %DATE% %TIME% realign: start with %CMD%
set "RPP_CMODS=%CMD%"
pushd "%CODE%"
python scripts\run_sites.py --root "%ROOT%" --source pds --zcam --sites rover_deck > "%OUT%\realign_log.txt" 2>&1
set "RC=!errorlevel!"
popd
set "RPP_CMODS=%INUSE%"
>> "%STATUS%" echo %DATE% %TIME% realign: exit !RC! - %BLK%\colmap\health\health.md
if "!RC!"=="0" ( > "%OUT%\realigned.txt" echo %DATE% %TIME% ) else ( set "BAD=realign" )
exit /b 0
