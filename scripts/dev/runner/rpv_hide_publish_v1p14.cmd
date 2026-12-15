@echo off
rem D:\rover_blocks\_transfer\rpv_hide_publish_v1p14.cmd (12 Dec 2026).  Christian, 13:35: "Hide every station made
rem before Dec 10 until they are regenerated."  D:\code\RPV\panos_hidden.json lists them (13 stations); this publishes
rem the list again without them and pushes the viewer.  No station is made or changed.  A hidden station comes back by
rem itself when it is made again (rpp.ibr.web.unhide_remade).
setlocal
set "T=D:\rover_blocks\_transfer"
set "CODE=D:\code\RPP_pub"
set "B=%T%\direct_test\rpp_v1p14_20261212_one.bundle"
if not exist "%B%" ( echo no %B% & pause & exit /b 2 )
if not exist "%CODE%\.git" git clone -q D:\code\RPP "%CODE%"
git -C "%CODE%" fetch -q "%B%" +v1p14:refs/remotes/bundle/v1p14one || ( echo STOPPED: fetch & pause & exit /b 2 )
git -C "%CODE%" checkout -q -f -B v1p14one refs/remotes/bundle/v1p14one
for %%F in (rpp_python.txt rpp_pds.txt rpp_scapes.txt rpp_cmods.txt) do if exist "D:\code\RPP\scripts\windows\%%F" copy /y "D:\code\RPP\scripts\windows\%%F" "%CODE%\scripts\windows\%%F" >nul
call "%CODE%\scripts\windows\rpp_env.bat"
set "PYTHONPATH=%CODE%\src"
set "RPP_HOME=%CODE%"
set "RPP_SCAPES=D:\rover_blocks_f3"
set "RPP_VIEWER_SRC=%CODE%\src\rpp\viewer"
set "RPP_NOPAUSE=1"
cd /d "%CODE%"
python -m rpp --log "%T%\rpv_hide_publish_log.txt" single-sites Sol0052 --root D:\rover_blocks_f3 --out D:\rover_stations --block-cameras NF --terrain regular --any-block --upload --no-hf-record --publish-only --instance hide_publish
echo exit %ERRORLEVEL% - log %T%\rpv_hide_publish_log.txt
pause
