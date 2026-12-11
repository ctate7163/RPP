@echo off
rem D:\rover_blocks\_transfer\zmast_tests_v1p13.cmd (10 Dec 2026).
rem Christian 16:53: "let's add the tests necessary to pin point the z34 frame in the mast frame relative to ncam and
rem the fiducials."  The 34 mm joint gives the right eye against the left; it does not place the pair on the mast.
rem Two existing studies do, by two independent routes:
rem   A  against the surveyed deck targets (rpp_studies.calibration.zcam_fiducials: every 34 mm frame that sees deck
rem      targets, through the deck_joint mast chain; the focal length on the law, and free):
rem        fid_pf3        the pf3 law                                fid_z34deck   the law of today's joint with the deck
rem        fid_early / fid_mid / fid_late   today's law, sols 0-400 / 400-1100 / 1100-2200 (does the mount move?)
rem   B  against the Navcam through the blocks (rpp_studies.calibration.zcam_mast_head: each station's Navcam frames
rem      fix the chain, its Mastcam-Z frames are read in the head frame):
rem        head_deck      the realigned deck block (waits for the realign of zdeck_joints to end: zdeck_status.txt)
rem        head_all       every finished Mastcam-Z block
rem   then zmast_summary.md: every estimate of the ZL and ZR centers in the level mast frame, and minus the NL center.
rem Reads blocks and PDS products, writes only D:\rover_blocks_f3\camera_analysis\zmast.  Runs beside the joints (light:
rem the first scan of the PDS products is the long part).  A step that fails does not stop the next.
setlocal EnableDelayedExpansion
set "T=D:\rover_blocks\_transfer"
set "CODE=D:\code\RPP_zmast"
set "ROOT=D:\rover_blocks_f3"
set "OUT=%ROOT%\camera_analysis\zmast"
set "ZD=%ROOT%\camera_analysis\zdeck"
set "STATUS=%T%\zmast_status.txt"
set "B=%T%\direct_test\rpp_v1p13_20261210q.bundle"
title zmast tests
>> "%STATUS%" echo %DATE% %TIME% started
if not exist "%CODE%\.git" git clone -q D:\code\RPP "%CODE%"
git -C "%CODE%" fetch -q "%T%\rpp_v1p13_20261209i.bundle" +v1p13:refs/remotes/bundle/v1p13i 2>nul
git -C "%CODE%" fetch -q "%B%" +v1p13:refs/remotes/bundle/v1p13 || ( >> "%STATUS%" echo %DATE% %TIME% FAILED: fetch & exit /b 2 )
git -C "%CODE%" checkout -q -f -B v1p13 refs/remotes/bundle/v1p13
for %%F in (rpp_python.txt rpp_pds.txt rpp_scapes.txt rpp_cmods.txt) do if exist "D:\code\RPP\scripts\windows\%%F" copy /y "D:\code\RPP\scripts\windows\%%F" "%CODE%\scripts\windows\%%F" >nul
call "%CODE%\scripts\windows\rpp_env.bat"
set "PYTHONPATH=%CODE%\src"
set "RPP_HOME=%CODE%"
set "RPP_SCAPES=%ROOT%"
if not defined RPP_PDS set "RPP_PDS=D:\data\m2020"
set "CHAIN=%CODE%\src\rpp_studies\calibration\data\deck_joint_mast_model_DJ32_20261107.json"
if not exist "%OUT%" mkdir "%OUT%"
cd /d "%CODE%"
set "CK=all"
call :fid fid_pf3 "%ROOT%\camera_analysis\pf3\final"
call :fid fid_z34deck "%ZD%\cmods_z34deck"
set "CK=early"
call :fid fid_early "%ZD%\cmods_z34deck" --sols 0 400
set "CK=mid"
call :fid fid_mid "%ZD%\cmods_z34deck" --sols 400 1100
set "CK=late"
call :fid fid_late "%ZD%\cmods_z34deck" --sols 1100 2200
python "%T%\zmast_summary.py" "%OUT%" > nul 2>&1
>> "%STATUS%" echo %DATE% %TIME% part A done - %OUT%\zmast_summary.md
set "LAB=%ROOT%\camera_analysis\rover_frame_labels.json"
if not exist "%LAB%" set "LAB=D:\rover_blocks\camera_analysis\rover_frame_labels.json"
if not exist "%LAB%" ( >> "%STATUS%" echo %DATE% %TIME% part B not run: no rover_frame_labels.json under camera_analysis & goto end )
>> "%STATUS%" echo %DATE% %TIME% part B: waiting for the realign of the deck block
:wait
findstr /c:"realign: exit" "%T%\zdeck_status.txt" >nul 2>&1 && goto realigned
ping -n 121 127.0.0.1 >nul
goto wait
:realigned
findstr /c:"realign: exit 0" "%T%\zdeck_status.txt" >nul 2>&1 || ( >> "%STATUS%" echo %DATE% %TIME% the realign did not end with exit 0 - head_deck reads the block as it is )
python -m rpp_studies.calibration.zcam_mast_head --root "%ROOT%" --chain "%CHAIN%" --labels "%LAB%" --blocks "%ROOT%\mars2020_sol_0009_rover_deck_zcam" --out "%OUT%\head_deck" --tag deck > "%OUT%\head_deck_log.txt" 2>&1
>> "%STATUS%" echo %DATE% %TIME% head_deck: exit %ERRORLEVEL%
python -m rpp_studies.calibration.zcam_mast_head --root "%ROOT%" --chain "%CHAIN%" --labels "%LAB%" --out "%OUT%\head_all" --tag all > "%OUT%\head_all_log.txt" 2>&1
>> "%STATUS%" echo %DATE% %TIME% head_all: exit %ERRORLEVEL%
:end
python "%T%\zmast_summary.py" "%OUT%" > nul 2>&1
>> "%STATUS%" echo %DATE% %TIME% done - %OUT%\zmast_summary.md
exit /b 0

:fid
>> "%STATUS%" echo %DATE% %TIME% %1: start
python -m rpp_studies.calibration.zcam_fiducials --pds "%RPP_PDS%" --out "%OUT%\%1" --zoom 34 --focal both --cmods %2 --cache "%OUT%\scan_cache_%CK%.json" %3 %4 %5 > "%OUT%\%1_log.txt" 2>&1
>> "%STATUS%" echo %DATE% %TIME% %1: exit %ERRORLEVEL%
exit /b 0
