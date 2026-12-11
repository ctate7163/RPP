@echo off
rem D:\rover_blocks\_transfer\pf3_tests_11_12_v1p13.cmd (11 Dec 2026).  Christian, 13:41: "run the pf3 test 11 (Hazcam
rem pupil), for the rear Hazcam statement".  pf3's final tests 11 and 12 never ran: the finaltests step was marked done on
rem 4 Dec by the repair (pf3_status.json: only tests 8, 9 and 13), and pre_paper_tests step 4 (9 Dec) only re-judged the
rem loops.  This runs them on the pf3 models, into pf3\tests:
rem   11  the rear Hazcam with its label E (about 1-2 h)
rem   12  the gauge of NL's cx: the Navcam joint with NL cx held, held 1 px away, and both held (several hours)
rem Reads the blocks and models; writes new files under pf3\tests only; promotes nothing.  Status lines go to
rem D:\rover_blocks\_transfer\pf3_tests_11_12_status.txt.   pf3_tests_11_12_v1p13.cmd 11   runs test 11 only.
setlocal EnableDelayedExpansion
set "T=D:\rover_blocks\_transfer"
set "CODE=D:\code\RPP_tests13"
set "PF3=D:\rover_blocks_f3\camera_analysis\pf3"
set "STATUS=%T%\pf3_tests_11_12_status.txt"
set "PICK=test11 test12"
if "%~1"=="11" set "PICK=test11"
if "%~1"=="12" set "PICK=test12"
title pf3 tests (%PICK%)
>> "%STATUS%" echo %DATE% %TIME% started: %PICK%
set "NB="
for /f "delims=" %%b in ('dir /b /a-d /o-d "%T%\rpp_v1p13_*.bundle" 2^>nul') do if not defined NB set "NB=%%b"
if not defined NB ( >> "%STATUS%" echo %DATE% %TIME% FAILED: no rpp_v1p13_*.bundle & exit /b 2 )
if not exist "%CODE%\.git" git clone -q D:\code\RPP "%CODE%"
git -C "%CODE%" fetch -q "%T%\rpp_v1p13_20261209i.bundle" +v1p13:refs/remotes/bundle/v1p13i >nul 2>&1
git -C "%CODE%" fetch -q "%T%\%NB%" +v1p13:refs/remotes/bundle/v1p13
git -C "%CODE%" checkout -q -f -B v1p13 refs/remotes/bundle/v1p13
for /f %%h in ('git -C "%CODE%" rev-parse --short HEAD') do set "HEAD=%%h"
>> "%STATUS%" echo %DATE% %TIME% code %NB% (%HEAD%)
call "%CODE%\scripts\windows\rpp_env.bat"
set "PYTHONPATH=%CODE%\src"
set "PIDS="
for /f "usebackq delims=" %%p in (`powershell -NoProfile -Command "(Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | Where-Object { $_.CommandLine -match 'rpp_studies\.calibration\.pf3' } | ForEach-Object { $_.ProcessId }) -join ' '"`) do set "PIDS=%%p"
if defined PIDS ( >> "%STATUS%" echo %DATE% %TIME% NOT RUN: a pf3 python is running ^(%PIDS%^) & exit /b 2 )
python -m rpp_studies.calibration.pf3 --root D:\rover_blocks_f3 --out "%PF3%" --cmods-from D:\rover_blocks_f3\cmods_freeze3 ^
  --blocks-file "%T%\navcam_giant_joint_blocks.txt" --hazcam-blocks-file "%T%\pf3_hazcam_blocks.txt" ^
  --tests-blocks-file "%T%\pf3_tests_blocks.txt" --pds D:\data\m2020 --max-loops 6 --no-wait ^
  --redo finaltests --final-tests %PICK% --tests-pick %PICK% > "%PF3%\tests_11_12_log.txt" 2>&1
set "RC=%ERRORLEVEL%"
set "LAST="
for /f "usebackq delims=" %%l in ("%PF3%\tests_11_12_log.txt") do set "LAST=%%l"
>> "%STATUS%" echo %DATE% %TIME% exit %RC%: !LAST:~0,300!
python -c "import json;d=json.load(open(r'%PF3%\pf3_status.json'));t=d.get('tests',{});print('; '.join(k+': '+str(t.get(k,{}).get('state')) for k in ('test11','test12')))" >> "%STATUS%" 2>&1
endlocal
exit /b 0
