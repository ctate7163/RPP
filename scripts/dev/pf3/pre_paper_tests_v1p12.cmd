@echo off
rem D:\rover_blocks\_transfer\pre_paper_tests_v1p12.cmd (copy of scripts\dev\pf3; 8 Dec 2026, z116; Christian 10:43: "put these tests together
rem into a command"; 10:45: "we want to know for sure if ncam has a thermal roll component").
rem The tests before paper 2, one after the other, in their own checkout (D:\code\RPP_tests, the newest bundle).
rem Each step is skipped when its result is already there, so the file can be run again after a stop.
rem   0  Navcam roll drivers (seconds): the stereo-roll pairs against temperature, local time and the sun's side of the
rem      head, the front Hazcams as the control  -> pf3\tests\navcam_roll_drivers
rem   1  sub-pixel fiducials (2-4 h): test 6's deck pairs again with the least-squares point-symmetry centers
rem      (RPP_FIDUCIAL_REFINE=lsq), the bar summary, then fiducial precision and the pointing split on them
rem      -> pf3\tests\T6_lsq (diff_bar.json, fiducial_precision\, pointing_split\)
rem   2  Navcam held-out law check (about 2 h): each leave-one-block-out law of loo_navcam_20261129 on the block it
rem      never saw, beside the full law  -> loo_navcam_20261129\lawcheck_heldout (heldout.md)
rem   3  Mastcam-Z 34 mm leave-one-out for Three Forks north and south (3-4 h), then the 18-block summary again
rem      -> loo_zcam34_20261127 (report.md; the earlier summary kept as *_before_threeforks)
rem   4  pf3 test 12, the gauge of NL's cx (several hours: three Navcam joints and the gauge test)
rem      -> pf3\tests\T12, pf3\tests\gauge.json and gauge.csv
rem Reads the blocks and models; writes NEW files only; promotes nothing.  The heavy RPV pass can keep running (both
rem slow down).  Status, a line per step: D:\rover_blocks\_transfer\pre_paper_tests_status.txt
rem Pick steps:  D:\rover_blocks\_transfer\pre_paper_tests_v1p12.cmd 0 2      (default: all, 0 to 4)
setlocal EnableDelayedExpansion
set "T=D:\rover_blocks\_transfer"
set "CODE=D:\code\RPP_tests"
set "ROOT=D:\rover_blocks_f3"
set "PF3=D:\rover_blocks_f3\camera_analysis\pf3"
set "PICS=D:\code\RPP\Claude outputs\pre_paper_tests_20261208"
set "STATUS=%T%\pre_paper_tests_status.txt"
set "STEPS=%*"
if "%STEPS%"=="" set "STEPS=0 1 2 3 4"
title pre-paper tests (%STEPS%)
>> "%STATUS%" echo %DATE% %TIME% started, steps %STEPS%

set "NB="
for /f "delims=" %%b in ('dir /b /a-d /o-d "%T%\ods_rpp_v1p10_*.bundle" 2^>nul') do if not defined NB set "NB=%%b"
if not exist "%CODE%\.git" git clone -q D:\code\RPP "%CODE%"
if not exist "%CODE%\.git" ( >> "%STATUS%" echo %DATE% %TIME% FAILED: could not clone D:\code\RPP to %CODE% & pause & exit /b 2 )
git -C "%CODE%" fetch -q "%T%\%NB%" +v1p10:refs/remotes/bundle/v1p10
git -C "%CODE%" checkout -q -f -B v1p10 refs/remotes/bundle/v1p10
if not exist "%CODE%\scripts\dev\pf3\navcam_roll_drivers.py" ( >> "%STATUS%" echo %DATE% %TIME% FAILED: %NB% is older than z116 & echo %NB% is older than z116 & pause & exit /b 2 )
for /f %%h in ('git -C "%CODE%" rev-parse --short HEAD') do set "HEAD=%%h"
>> "%STATUS%" echo %DATE% %TIME% code %NB% (%HEAD%)
call "%CODE%\scripts\windows\rpp_env.bat"
set "PYTHONPATH=%CODE%\src"
if not exist "%PICS%" mkdir "%PICS%"

for %%s in (%STEPS%) do call :step%%s
>> "%STATUS%" echo %DATE% %TIME% all steps done
echo.
echo done - %STATUS%
echo figures and reports: %PICS%
pause
endlocal
exit /b 0

rem ---------------------------------------------------------------- 0  roll drivers
:step0
set "O=%PF3%\tests\navcam_roll_drivers"
if exist "%O%\navcam_roll_drivers.md" ( >> "%STATUS%" echo %DATE% %TIME% step 0 already done & exit /b 0 )
if not exist "%O%" mkdir "%O%"
echo step 0: Navcam roll drivers
python "%CODE%\scripts\dev\pf3\navcam_roll_drivers.py" --pf3 "%PF3%" --root "%ROOT%" --out "%O%" > "%O%\log.txt" 2>&1
call :done 0 "%O%\log.txt"
copy /y "%O%\navcam_roll_drivers.md" "%PICS%\" >nul 2>&1
copy /y "%O%\navcam_roll_drivers.png" "%PICS%\" >nul 2>&1
exit /b 0

rem ---------------------------------------------------------------- 1  sub-pixel fiducials over test 6
:step1
set "O=%PF3%\tests\T6_lsq"
if not exist "%O%" mkdir "%O%"
if not exist "%O%\deck_pairs.csv" (
  echo step 1: test 6 deck pairs with sub-pixel fiducials - 2 to 4 hours
  set "RPP_FIDUCIAL_REFINE=lsq"
  set "RPP_CMODS=%PF3%\final"
  python -m rpp_studies.calibration.deck_rig_trend --pds D:\data\m2020 --joint "%PF3%\final" --root "%ROOT%" --out "%O%" --workers 6 > "%O%\deck_pairs_log.txt" 2>&1
  set "RPP_FIDUCIAL_REFINE="
  set "RPP_CMODS="
  call :done 1a "%O%\deck_pairs_log.txt"
)
if not exist "%O%\deck_pairs.csv" ( >> "%STATUS%" echo %DATE% %TIME% step 1 FAILED: no deck_pairs.csv - %O%\deck_pairs_log.txt & exit /b 0 )
python -c "import csv,json,sys; from rpp_studies.calibration.pf3_tests import bar_summary; o=sys.argv[1]; s=bar_summary(list(csv.DictReader(open(o+r'\deck_pairs.csv',encoding='utf-8')))); open(o+r'\diff_bar.json','w',encoding='utf-8').write(json.dumps(s,indent=1,default=float)); print('bar', s.get('minus_survey_ppm'), 'ppm vs survey;', s.get('used'), 'pairs')" "%O%" > "%O%\diff_bar_log.txt" 2>&1
call :done 1b "%O%\diff_bar_log.txt"
if not exist "%O%\fiducial_precision\fiducial_precision.json" (
  python "%CODE%\scripts\dev\pf3\fiducial_precision.py" --pf3 "%PF3%" --root "%ROOT%" --t6 "%O%" --out "%O%\fiducial_precision" > "%O%\fiducial_precision_log.txt" 2>&1
  call :done 1c "%O%\fiducial_precision_log.txt"
)
if not exist "%O%\pointing_split\pointing_split.md" (
  python "%CODE%\scripts\dev\pf3\pointing_split.py" "%PF3%" --root "%ROOT%" --t6 "%O%" --out "%O%\pointing_split" > "%O%\pointing_split_log.txt" 2>&1
  call :done 1d "%O%\pointing_split_log.txt"
)
copy /y "%O%\diff_bar.json" "%PICS%\T6_lsq_diff_bar.json" >nul 2>&1
copy /y "%O%\fiducial_precision\*.md" "%PICS%\" >nul 2>&1
copy /y "%O%\fiducial_precision\*.png" "%PICS%\" >nul 2>&1
copy /y "%O%\pointing_split\pointing_split.md" "%PICS%\pointing_split_lsq.md" >nul 2>&1
exit /b 0

rem ---------------------------------------------------------------- 2  Navcam held-out law check
:step2
set "L=%ROOT%\camera_analysis\loo_navcam_20261129"
set "O=%L%\lawcheck_heldout"
if exist "%O%\heldout.md" ( >> "%STATUS%" echo %DATE% %TIME% step 2 already done & exit /b 0 )
if not exist "%O%" mkdir "%O%"
echo step 2: Navcam held-out law check - about 2 hours
python "%CODE%\scripts\dev\pf3\loo_lawcheck.py" --loo "%L%" --out "%O%" > "%O%\loo_lawcheck_log.txt" 2>&1
call :done 2 "%O%\loo_lawcheck_log.txt"
copy /y "%O%\heldout.md" "%PICS%\navcam_heldout.md" >nul 2>&1
exit /b 0

rem ---------------------------------------------------------------- 3  Z34 leave-one-out, Three Forks
:step3
set "L=%ROOT%\camera_analysis\loo_zcam34_20261127"
if exist "%L%\without_threeforks_south_exit.json" if exist "%L%\without_threeforks_north_exit.json" ( >> "%STATUS%" echo %DATE% %TIME% step 3 already done & exit /b 0 )
echo step 3: Mastcam-Z 34 mm leave-one-out, Three Forks north and south - 3 to 4 hours
python "%CODE%\scripts\dev\pf3\loo_zcam34_threeforks.py" --loo "%L%" --code "%NB% %HEAD%" > "%L%\threeforks_log.txt" 2>&1
call :done 3 "%L%\threeforks_log.txt"
copy /y "%L%\report.md" "%PICS%\loo_zcam34_report.md" >nul 2>&1
exit /b 0

rem ---------------------------------------------------------------- 4  pf3 test 12
:step4
if exist "%PF3%\tests\gauge.csv" ( >> "%STATUS%" echo %DATE% %TIME% step 4 already done ^(tests\gauge.csv^) & exit /b 0 )
set "PIDS="
for /f "usebackq delims=" %%p in (`powershell -NoProfile -Command "(Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | Where-Object { $_.CommandLine -match 'rpp_studies\.calibration\.pf3' } | ForEach-Object { $_.ProcessId }) -join ' '"`) do set "PIDS=%%p"
if defined PIDS ( >> "%STATUS%" echo %DATE% %TIME% step 4 NOT RUN: a pf3 python is running ^(%PIDS%^) & exit /b 0 )
echo step 4: pf3 test 12 - several hours
python -m rpp_studies.calibration.pf3 --root D:\rover_blocks_f3 --out "%PF3%" --cmods-from D:\rover_blocks_f3\cmods_freeze3 ^
  --blocks-file "%T%\navcam_giant_joint_blocks.txt" --hazcam-blocks-file "%T%\pf3_hazcam_blocks.txt" ^
  --tests-blocks-file "%T%\pf3_tests_blocks.txt" --pds D:\data\m2020 --max-loops 6 --tests-pick test12 --zbase-zooms --no-wait ^
  > "%PF3%\test12_log.txt" 2>&1
call :done 4 "%PF3%\test12_log.txt"
copy /y "%PF3%\tests\gauge.csv" "%PICS%\test12_gauge.csv" >nul 2>&1
copy /y "%PF3%\tests\gauge.json" "%PICS%\test12_gauge.json" >nul 2>&1
exit /b 0

rem ---------------------------------------------------------------- a status line with the log's last line
:done
set "RC=%ERRORLEVEL%"
set "LAST="
if exist "%~2" for /f "usebackq delims=" %%l in ("%~2") do set "LAST=%%l"
>> "%STATUS%" echo %DATE% %TIME% step %1 exit %RC%: !LAST:~0,300!
exit /b 0
