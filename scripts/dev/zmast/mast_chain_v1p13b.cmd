@echo off
rem D:\rover_blocks\_transfer\mast_chain_v1p13b.cmd (10 Dec 2026, 17:05) - the same as mast_chain_v1p13.cmd, made to run
rem BESIDE the zoom joints (Christian 17:03: "should I stop the current zcam joint and run these first?" - no need: the
rem joints do not use the mast chain, and the chain needs only the 34 mm law, done at 14:58):
rem   * a step whose result exists is skipped, so a second run (the queued task 0011 after 0010) only rewrites the report;
rem   * the steps that read the deck block wait until zdeck_status.txt says "realign: exit" (about 19:00).
rem Start it by hand now, or let task 0011 run it after task 0010.
rem Christian 16:57: "refine a new mast chain from recent results.  ensure that it is consistent with the fiducials.
rem put that in the special queue."
rem   1  the Navcam chain of pf3's last deck joint (D6, 191 stations, the pf3 final cameras) written in the form rpp.mast
rem      reads: deck_joint_mast_model_PF3D6_20261210.json  (the chain in use is DJ32 of 7 Nov)
rem   2  the Mastcam-Z 34 mm cameras against the surveyed deck targets (zcam_fiducials, focal on the law and free):
rem        fid_new    through the new chain, the 34 mm law of today's joint with the deck
rem        fid_dj32   through DJ32, the same law (does the new chain fit the fiducials at least as well?)
rem        fid_pf3law through the new chain, the pf3 law (how much the law moves the answer)
rem        fid_early / fid_mid / fid_late   new chain, sols 0-400 / 400-1100 / 1100-2200
rem   3  against the Navcam through the realigned deck block (zcam_mast_head): head_deck_new, head_deck_dj32; and
rem      head_all_new: every finished Mastcam-Z block
rem   4  M2020_mast_chain_PF3D6_Z34_20261210.json (the chain with the 34 mm mount of each eye), mast_chain_report.md
rem      (the consistency checks) and zmast_summary.md (every estimate side by side)
rem Reads blocks and PDS products; writes only D:\rover_blocks_f3\camera_analysis\mast_chain_20261210.  A candidate:
rem nothing is promoted.  A step that fails does not stop the next; the task's exit code is the report's (1: a check
rem not ok or no Mastcam-Z fit).
setlocal EnableDelayedExpansion
set "T=D:\rover_blocks\_transfer"
set "CODE=D:\code\RPP_zmast"
set "ROOT=D:\rover_blocks_f3"
set "OUT=%ROOT%\camera_analysis\mast_chain_20261210"
set "ZD=%ROOT%\camera_analysis\zdeck"
set "STATUS=%T%\mast_chain_status.txt"
set "B=%T%\direct_test\rpp_v1p13_20261210q.bundle"
title mast chain (b)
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
set "DJ32=%CODE%\src\rpp_studies\calibration\data\deck_joint_mast_model_DJ32_20261107.json"
set "NEW=%OUT%\deck_joint_mast_model_PF3D6_20261210.json"
set "LAWNEW=%ZD%\cmods_z34deck"
if not exist "%LAWNEW%\M2020_ZCAM034_focus_model.json" set "LAWNEW=%ROOT%\camera_analysis\pf3\final"
set "LAB=%ROOT%\camera_analysis\rover_frame_labels.json"
set "DECK=%ROOT%\mars2020_sol_0009_rover_deck_zcam"
if not exist "%OUT%" mkdir "%OUT%"
cd /d "%CODE%"
if not exist "%NEW%" python "%T%\mast_chain_build.py" navcam "%ROOT%\camera_analysis\pf3\D6\eod_report.json" "%OUT%" > "%OUT%\navcam_log.txt" 2>&1
>> "%STATUS%" echo %DATE% %TIME% navcam chain: exit %ERRORLEVEL% (law folder %LAWNEW%)
if not exist "%NEW%" ( >> "%STATUS%" echo %DATE% %TIME% FAILED: no %NEW% & exit /b 2 )
set "CK=all"
call :fid fid_new "%NEW%" "%LAWNEW%"
call :fid fid_dj32 "%DJ32%" "%LAWNEW%"
call :fid fid_pf3law "%NEW%" "%ROOT%\camera_analysis\pf3\final"
set "CK=early"
call :fid fid_early "%NEW%" "%LAWNEW%" --sols 0 400
set "CK=mid"
call :fid fid_mid "%NEW%" "%LAWNEW%" --sols 400 1100
set "CK=late"
call :fid fid_late "%NEW%" "%LAWNEW%" --sols 1100 2200
call :waitrealign
call :head head_deck_new "%NEW%" --blocks "%DECK%"
call :head head_deck_dj32 "%DJ32%" --blocks "%DECK%"
call :head head_all_new "%NEW%"
python "%T%\zmast_summary.py" "%OUT%" > nul 2>&1
python "%T%\mast_chain_build.py" finish "%OUT%" "%ZD%\Z034_deck\M2020_ZCAM034_focus_model.json" > "%OUT%\finish_log.txt" 2>&1
set "RC=%ERRORLEVEL%"
>> "%STATUS%" echo %DATE% %TIME% done: exit %RC% - %OUT%\mast_chain_report.md
exit /b %RC%

:fid
if exist "%OUT%\%1\zcam34_fiducial_anchor.json" ( >> "%STATUS%" echo %DATE% %TIME% %1: done before - skipped & exit /b 0 )
>> "%STATUS%" echo %DATE% %TIME% %1: start
python -m rpp_studies.calibration.zcam_fiducials --pds "%RPP_PDS%" --out "%OUT%\%1" --zoom 34 --focal both --chain %2 --cmods %3 --cache "%OUT%\scan_cache_%CK%.json" %4 %5 %6 > "%OUT%\%1_log.txt" 2>&1
>> "%STATUS%" echo %DATE% %TIME% %1: exit %ERRORLEVEL%
exit /b 0

:head
if exist "%OUT%\%1\zcam_mast_head_%1.json" ( >> "%STATUS%" echo %DATE% %TIME% %1: done before - skipped & exit /b 0 )
if not exist "%LAB%" ( >> "%STATUS%" echo %DATE% %TIME% %1 not run: no %LAB% & exit /b 0 )
python -m rpp_studies.calibration.zcam_mast_head --root "%ROOT%" --chain %2 --labels "%LAB%" %3 %4 --out "%OUT%\%1" --tag %1 > "%OUT%\%1_log.txt" 2>&1
>> "%STATUS%" echo %DATE% %TIME% %1: exit %ERRORLEVEL%
exit /b 0

:waitrealign
findstr /c:"realign: exit" /c:"realign: done before" "%T%\zdeck_status.txt" >nul 2>&1 && goto realigned
>> "%STATUS%" echo %DATE% %TIME% waiting for the deck block's realign (zdeck_status.txt)
:rwait
ping -n 121 127.0.0.1 >nul
findstr /c:"realign: exit" /c:"realign: done before" "%T%\zdeck_status.txt" >nul 2>&1 || goto rwait
:realigned
findstr /c:"realign: exit 0" /c:"realign: done before" "%T%\zdeck_status.txt" >nul 2>&1 || >> "%STATUS%" echo %DATE% %TIME% the realign did not end with exit 0 - the deck block is read as it is
exit /b 0
