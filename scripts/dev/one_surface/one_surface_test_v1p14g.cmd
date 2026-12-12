@echo off
rem D:\rover_blocks\_transfer\one_surface_test_v1p14g.cmd (12 Dec 2026, 16:50, RPP 1.1.4.dev11: dev10 + 16 workers, the mask model reads the renders, records copied for rpi).
rem Christian, 13:18: "The full-3d terrain should be one surface made from the poisson mesh" - mesh once in range-warped
rem space, trim the underside, the layers check - and the three-station rule: "no mesher change goes into the runners
rem until it has been run on three stations (one rough, one Mastcam-Z) and the checks have been compared before and
rem after".  The code is direct_test\rpp_v1p14_20261212_one7.bundle: NO runner takes a bundle from direct_test.
rem   1  copies of Sol0052 (flat), Sol0477 (rough), Sol0484_Z34 (Mastcam-Z, rough), Sol0073 (the artifact to the
rem      south-southeast) in D:\rover_stations_test\one_surface7; D:\rover_stations is only read; nothing is published
rem   2  before: layers, holes, curtains, surface check of the copies as they are   (_checks\before.json)
rem   3  each station made again whole on its copy (mesh, depth maps, panoramas, model), as rpv_process5.py does
rem   4  after, and _checks\summary.txt: before -> after, every number that got worse marked, a VERDICT line
rem One argument or more: the stations to run instead.
setlocal EnableDelayedExpansion
set "T=D:\rover_blocks\_transfer"
set "CODE=D:\code\RPP_one"
set "B=%T%\direct_test\rpp_v1p14_20261212_one7.bundle"
set "ROOT=D:\rover_blocks_f3"
set "SRC=D:\rover_stations"
set "D1=D:\rover_stations_test\one_surface7"
set "STATUS=%T%\one_surface_test_status.txt"
set "ST=Sol0052 Sol0477 Sol0484_Z34 Sol0073"
if not "%~1"=="" set "ST=%*"
title one surface test
>> "%STATUS%" echo %DATE% %TIME% started: %ST%
if not exist "%B%" ( >> "%STATUS%" echo %DATE% %TIME% FAILED: no %B% & exit /b 2 )
if not exist "%CODE%\.git" git clone -q D:\code\RPP "%CODE%"
git -C "%CODE%" fetch -q "%B%" +v1p14:refs/remotes/bundle/v1p14one || ( >> "%STATUS%" echo %DATE% %TIME% FAILED: fetch & exit /b 2 )
git -C "%CODE%" checkout -q -f -B v1p14one refs/remotes/bundle/v1p14one
for /f %%h in ('git -C "%CODE%" rev-parse --short HEAD') do >> "%STATUS%" echo %DATE% %TIME% code %%h
findstr /c:"FIDUCIAL_BY_EYE_M" "%CODE%\src\rpp\ibr\rover_model.py" >nul || ( >> "%STATUS%" echo %DATE% %TIME% FAILED: the bundle has no one-surface mesher & exit /b 2 )
for %%F in (rpp_python.txt rpp_pds.txt rpp_scapes.txt rpp_cmods.txt) do if exist "D:\code\RPP\scripts\windows\%%F" copy /y "D:\code\RPP\scripts\windows\%%F" "%CODE%\scripts\windows\%%F" >nul
call "%CODE%\scripts\windows\rpp_env.bat"
set "PYTHONPATH=%CODE%\src"
set "RPP_HOME=%CODE%"
set "RPP_SCAPES=%ROOT%"
set "RPP_VIEWER_SRC=%CODE%\src\rpp\viewer"
set "RPP_NOPAUSE=1"
set "KMP_DUPLICATE_LIB_OK=TRUE"
if not defined RPP_CMODS set "RPP_CMODS=D:\rover_blocks_f3\cmods_freeze3"
if not defined RPP_CHECKPOINTS set "RPP_CHECKPOINTS=D:\code\RPP\checkpoints"
if not defined RPP_PDS set "RPP_PDS=D:\data\m2020"
set "RPP_IBR_WORKERS=16"
set "RPP_STATION_SURFACE=direct"
cd /d "%CODE%"
if not exist "%D1%" mkdir "%D1%"
for %%s in (%ST%) do if not exist "%D1%\%%s\station.json" (
  >> "%STATUS%" echo !DATE! !TIME! copying %%s
  robocopy "%SRC%\%%s" "%D1%\%%s" /E /XF *.mp4 /NFL /NDL /NJH /NJS /NP >nul
)
if not exist "%D1%\_checks\before.json" python "%CODE%\scripts\dev\one_surface\one_surface_check.py" check "%D1%" before > "%D1%\check_before_log.txt" 2>&1
>> "%STATUS%" echo %DATE% %TIME% before: exit %ERRORLEVEL%
if not exist "%D1%\_checks\render_classes_before.json" python "%CODE%\scripts\dev\one_surface\render_classes.py" "%D1%" before > "%D1%\render_classes_before_log.txt" 2>&1
>> "%STATUS%" echo %DATE% %TIME% render classes before: exit %ERRORLEVEL% ^(2 = not run^)
for %%s in (%ST%) do (
  >> "%STATUS%" echo !DATE! !TIME! %%s: start
  python -m rpp --log "%D1%\one_surface_log_%%s.txt" single-sites %%s --root "%ROOT%" --out "%D1%" --block-cameras NF --terrain regular --any-block --steps mesh depthmaps ods --no-upload --instance one_surface_test
  >> "%STATUS%" echo !DATE! !TIME! %%s: exit !ERRORLEVEL! - %D1%\one_surface_log_%%s.txt
)
python "%CODE%\scripts\dev\one_surface\one_surface_check.py" check "%D1%" after > "%D1%\check_after_log.txt" 2>&1
>> "%STATUS%" echo %DATE% %TIME% after: exit %ERRORLEVEL%
python "%CODE%\scripts\dev\one_surface\render_classes.py" "%D1%" after > "%D1%\render_classes_after_log.txt" 2>&1
>> "%STATUS%" echo %DATE% %TIME% render classes after: exit %ERRORLEVEL% ^(2 = not run^)
python "%CODE%\scripts\dev\one_surface\one_surface_check.py" summary "%D1%" > "%D1%\summary_log.txt" 2>&1
>> "%STATUS%" echo %DATE% %TIME% summary: exit %ERRORLEVEL% ^(1 = something got worse^) - %D1%\_checks\summary.txt
findstr /c:"VERDICT" "%D1%\_checks\summary.txt" >> "%STATUS%" 2>nul
rem the records where rpi reads (D:\rover_stations): numbers, the worst frames' pictures, each station's log
robocopy "%D1%\_checks" "D:\rover_stations\_checks\one_surface7" /E /NFL /NDL /NJH /NJS /NP >nul
robocopy "%D1%" "D:\rover_stations\_checks\one_surface7\logs" *.txt /NFL /NDL /NJH /NJS /NP >nul
>> "%STATUS%" echo %DATE% %TIME% records for rpi: D:\rover_stations\_checks\one_surface7
>> "%STATUS%" echo %DATE% %TIME% done
endlocal
exit /b 0
