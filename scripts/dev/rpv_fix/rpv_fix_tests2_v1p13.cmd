@echo off
rem D:\rover_blocks\_transfer\rpv_fix_tests2_v1p13.cmd (10 Dec 2026, RPP 1.1.3.dev14, bundle p).
rem Replaces direct_surface_test_v1p13b.cmd and skyline_test_v1p13.cmd: both ran rpp against D:\rover_blocks (the
rem default root) - the aligned blocks are in D:\rover_blocks_f3 - so "rpp ods" stopped at once (exit 2) and neither
rem test made anything.  This one runs the stations as rpv_process2.py does (--root D:\rover_blocks_f3 --terrain
rem regular --any-block, the same environment), on copies; D:\rover_stations is only read; nothing is published.
rem   1  direct surface: the full 3D model of Sol1454 Sol0073 Sol0086 Sol2022 made again in
rem      D:\rover_stations_test\direct (the copies of 13:00 are there), checked against the block mesh:
rem      _checks\after.json and _checks\summary.txt                                           about 1-1.5 h
rem   2  Hazcam record: the rover fit of the Sol1454 copy alone (rover_fit.json: hazcam_pairs)      about 1 min
rem   3  skyline: the panoramas of the Sol2022 copy in D:\rover_stations_test\skyline rendered again
rem      (--steps ods --force --no-station-mesh)                                               about 25-45 min
rem   4  clean: a FRESH copy of Sol0086 in D:\rover_stations_test\clean through the model step alone, as the RPV run
rem      will do it (the first test's copies had been through two runs): its model check's flags      about 15 min
rem Second round (16:40): steps skyline and clean by default, with bundle p (the gain's second form).
rem A step that fails does not stop the next.  Steps by name:  rpv_fix_tests2_v1p13.cmd skyline   (direct, hazcam, skyline)
setlocal EnableDelayedExpansion
set "T=D:\rover_blocks\_transfer"
set "CODE=D:\code\RPP_fix"
set "B=%T%\direct_test\rpp_v1p13_20261210p.bundle"
set "ROOT=D:\rover_blocks_f3"
set "SRC=D:\rover_stations"
set "D1=D:\rover_stations_test\direct"
set "D3=D:\rover_stations_test\skyline"
set "STATUS=%T%\rpv_fix_tests2_status.txt"
set "STEPS=skyline clean"
if not "%~1"=="" set "STEPS=%*"
title rpv fix tests 2
>> "%STATUS%" echo %DATE% %TIME% started: %STEPS%
if not exist "%B%" ( >> "%STATUS%" echo %DATE% %TIME% FAILED: no %B% & exit /b 2 )
if not exist "%CODE%\.git" git clone -q D:\code\RPP "%CODE%"
git -C "%CODE%" fetch -q "%T%\rpp_v1p13_20261209i.bundle" +v1p13:refs/remotes/bundle/v1p13i 2>nul
git -C "%CODE%" fetch -q "%B%" +v1p13:refs/remotes/bundle/v1p13 || ( >> "%STATUS%" echo %DATE% %TIME% FAILED: fetch & exit /b 2 )
git -C "%CODE%" checkout -q -f -B v1p13 refs/remotes/bundle/v1p13
for /f %%h in ('git -C "%CODE%" rev-parse --short HEAD') do >> "%STATUS%" echo %DATE% %TIME% code %%h
for %%F in (rpp_python.txt rpp_pds.txt rpp_scapes.txt rpp_cmods.txt) do if exist "D:\code\RPP\scripts\windows\%%F" copy /y "D:\code\RPP\scripts\windows\%%F" "%CODE%\scripts\windows\%%F" >nul
call "%CODE%\scripts\windows\rpp_env.bat"
rem the environment of rpv_process2.py (station_env)
set "PYTHONPATH=%CODE%\src"
set "RPP_HOME=%CODE%"
set "RPP_SCAPES=%ROOT%"
set "RPP_VIEWER_SRC=%CODE%\src\rpp\viewer"
set "RPP_NOPAUSE=1"
set "KMP_DUPLICATE_LIB_OK=TRUE"
if not defined RPP_CMODS set "RPP_CMODS=D:\rover_blocks_f3\cmods_freeze3"
if not defined RPP_CHECKPOINTS set "RPP_CHECKPOINTS=D:\code\RPP\checkpoints"
if not defined RPP_PDS set "RPP_PDS=D:\data\m2020"
if not defined RPP_IBR_WORKERS set "RPP_IBR_WORKERS=8"
set "RPP_STATION_SURFACE=direct"
>> "%STATUS%" echo %DATE% %TIME% root %ROOT%, models %RPP_CMODS%
cd /d "%CODE%"
for %%s in (%STEPS%) do call :%%s
>> "%STATUS%" echo %DATE% %TIME% done
exit /b 0

:direct
set "ST=Sol1454 Sol0073 Sol0086 Sol2022"
if not exist "%D1%" mkdir "%D1%"
for %%s in (%ST%) do if not exist "%D1%\%%s\station.json" (
  >> "%STATUS%" echo !DATE! !TIME! direct: copying %%s
  robocopy "%SRC%\%%s" "%D1%\%%s" /E /XF *.mp4 /NFL /NDL /NJH /NJS /NP >nul
)
if not exist "%D1%\_checks\before.json" python "%T%\direct_surface_check.py" check "%D1%" before > "%D1%\check_before_log.txt" 2>&1
>> "%STATUS%" echo %DATE% %TIME% direct: the model step
python -m rpp --log "%D1%\direct_test_log2.txt" single-sites %ST% --root "%ROOT%" --out "%D1%" --block-cameras NF --terrain regular --any-block --station-mesh-only --no-upload --instance direct_test
>> "%STATUS%" echo %DATE% %TIME% direct: the model step: exit %ERRORLEVEL% - %D1%\direct_test_log2.txt
python "%T%\direct_surface_check.py" check "%D1%" after > "%D1%\check_after_log.txt" 2>&1
>> "%STATUS%" echo %DATE% %TIME% direct: the check after: exit %ERRORLEVEL%
python "%T%\direct_surface_check.py" summary "%D1%" > nul 2>&1
>> "%STATUS%" echo %DATE% %TIME% direct: %D1%\_checks\summary.txt
exit /b 0

:hazcam
if not exist "%D1%\Sol1454\with_rover\rover_fit.json" ( >> "%STATUS%" echo %DATE% %TIME% hazcam: no copy of Sol1454 - run the direct step first & exit /b 0 )
python -m rpp.ibr.rover_fit "%ROOT%\mars2020_sol_1451_bell_island" --out "%D1%\Sol1454\with_rover" > "%D1%\hazcam_fit_log.txt" 2>&1
>> "%STATUS%" echo %DATE% %TIME% hazcam: the rover fit of the Sol1454 copy: exit %ERRORLEVEL% - %D1%\Sol1454\with_rover\rover_fit.json
exit /b 0

:skyline
if not exist "%D3%" mkdir "%D3%"
>> "%STATUS%" echo %DATE% %TIME% skyline: copying Sol2022
robocopy "%SRC%\Sol2022" "%D3%\Sol2022" /E /XF *.mp4 /NFL /NDL /NJH /NJS /NP >nul
>> "%STATUS%" echo %DATE% %TIME% skyline: the panoramas
python -m rpp --log "%D3%\skyline_test_log3.txt" single-sites Sol2022 --root "%ROOT%" --out "%D3%" --block-cameras NF --terrain regular --any-block --steps ods --force --no-station-mesh --no-upload --instance skyline_test2
>> "%STATUS%" echo %DATE% %TIME% skyline: the panoramas: exit %ERRORLEVEL% - %D3%\skyline_test_log3.txt
exit /b 0

:clean
set "D4=D:\rover_stations_test\clean"
if not exist "%D4%" mkdir "%D4%"
>> "%STATUS%" echo %DATE% %TIME% clean: copying Sol0086
robocopy "%SRC%\Sol0086" "%D4%\Sol0086" /E /XF *.mp4 /NFL /NDL /NJH /NJS /NP >nul
python -m rpp --log "%D4%\clean_test_log.txt" single-sites Sol0086 --root "%ROOT%" --out "%D4%" --block-cameras NF --terrain regular --any-block --station-mesh-only --no-upload --instance clean_test
>> "%STATUS%" echo %DATE% %TIME% clean: the model step: exit %ERRORLEVEL% - %D4%\model_checks.json
exit /b 0
