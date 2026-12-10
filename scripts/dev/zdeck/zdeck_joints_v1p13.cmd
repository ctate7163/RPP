@echo off
rem D:\rover_blocks\_transfer\zdeck_joints_v1p13.cmd (10 Dec 2026, RPP 1.1.3; Christian 08:22: "Is the focus law good for
rem these short focus? To find out, let's add this block to the zcam joints").
rem The Mastcam-Z zoom joints again with the rover-deck block (deck frames 1-3 m away) added to the joint's blocks.
rem A test: nothing is promoted, paper 2 stays on pf3.  Same settings as the joint it is compared with:
rem   48, 63 mm   pf3c's (--zcam-seq-gauge sum_to_zero; Rose River Falls ZCAM08462 left out at 63 mm), models of
rem               pf3c\final  -> compare with pf3c\Z048_held, Z063_held
rem   34 mm       pf3's (prior gauge), models of pf3\final            -> compare with Z034_base made here (the same
rem               joint without the deck block, on the blocks as they stand now; pf3's own 34 mm joint is 3 Dec's)
rem   110 mm      not run: the deck's sol 368 right-eye 110 mm states do not hold (121 px scatter about the law)
rem Order: 48 mm (about 1.5 h), 63 mm (about 5 h), 34 mm with the deck (about 7 h), 34 mm without (about 6 h).
rem Each joint's report.md and zcam_efl_vs_focus.png show the deck's bins against the law (the diagnostic pass).
rem Resumable: a zoom whose zcam_joint.json is written is skipped.  Stop: close the window.
rem   zdeck_joints_v1p13.cmd 48 63          only these
setlocal EnableDelayedExpansion
set "T=D:\rover_blocks\_transfer"
set "CODE=D:\code\RPP_zdeck"
set "ROOT=D:\rover_blocks_f3"
set "OUT=%ROOT%\camera_analysis\zdeck"
set "STATUS=%T%\zdeck_status.txt"
set "ZG=zcam34_joint,zcam_consensus"
set "STEPS=48 63 34 34base"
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
call "%CODE%\scripts\windows\rpp_env.bat"
set "PYTHONPATH=%CODE%\src"
if not exist "%OUT%" mkdir "%OUT%"
copy /y "%T%\zdeck_prep.py" "%OUT%\zdeck_prep.py" >nul
python "%OUT%\zdeck_prep.py" sites "%OUT%" || ( >> "%STATUS%" echo %DATE% %TIME% FAILED: sites file & pause & exit /b 2 )
set "SF=%OUT%\sites_deck.json"
for %%s in (%STEPS%) do call :one %%s
>> "%STATUS%" echo %DATE% %TIME% all done - %OUT%
echo all done - %OUT%  (zdeck_status.txt)
pause
exit /b 0

:one
set "S=%~1"
set "Z=%S:base=%"
set "GAUGE="
set "LO="
set "LOARG="
set "CM=%ROOT%\camera_analysis\pf3c\final"
if "%Z%"=="34" set "CM=%ROOT%\camera_analysis\pf3\final"
if not "%Z%"=="34" set "GAUGE=--zcam-seq-gauge sum_to_zero"
if "%Z%"=="63" set "LO=rose_river_falls:*ZCAM08462*"
if defined LO set "LOARG=--zcam-leave-out %LO%"
if "%S%"=="34base" ( set "G=%ZG%" & set "D=%OUT%\Z034_base" ) else ( set "G=%ZG%,deck_zjoint" & set "D=%OUT%\Z0%Z%_deck" )
if exist "%D%\zcam_joint.json" ( >> "%STATUS%" echo %DATE% %TIME% %S%: done before - skipped & exit /b 0 )
if not "%S%"=="34base" (
  python "%OUT%\zdeck_prep.py" check %Z% %G% "%SF%" %ROOT% %LO% > "%OUT%\check_%S%.txt" 2>&1
  if errorlevel 1 ( >> "%STATUS%" echo %DATE% %TIME% %S%: rover_deck not taken - see %OUT%\check_%S%.txt & exit /b 0 )
)
>> "%STATUS%" echo %DATE% %TIME% %S%: start (%D%)
set "RPP_CMODS=%CM%"
python -m rpp_studies.calibration calib zcam --zoom %Z% --group %G% --sites-file "%SF%" --root %ROOT% --no-promote --wait-h 0 --out "%D%" %GAUGE% %LOARG% > "%OUT%\zcam%S%.log" 2>&1
>> "%STATUS%" echo %DATE% %TIME% %S%: exit !errorlevel! - %D%\report.md
exit /b 0
