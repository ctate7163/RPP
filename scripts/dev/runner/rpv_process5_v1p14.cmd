@echo off
rem D:\rover_blocks\_transfer\rpv_process5_v1p14.cmd (11 Dec 2026, RPP 1.1.4).  As rpv_process4_v1p14.cmd, with rpv_process5.py:
rem after a restart the cut-off station is waited for, not recorded as made.  Use this one at the next restart.  Christian, 15:13: "let's start new launchers
rem and have them idle until the new versions are running."  Starts rpv_process5.py in a loop: the short list, then OEB
rem onward in chronological order, on the newest rpp_v1p14_*.bundle (it idles until one is there).  Stations made on
rem bundle q of 1.1.3 are NOT made again (rpv_process5.py, SAME_PRODUCTS).  Stop the 1.1.3 window (rpv_process2) first:
rem its unfinished station is taken up here about 15 minutes after its log was last written.  Close the window to stop.
rem   D:\rover_blocks\_transfer\rpv_process5_v1p14.cmd            forward
rem   D:\rover_blocks\_transfer\rpv_process5_v1p14.cmd reverse    from the last block backward (a second window)
setlocal
set "TR=D:\rover_blocks\_transfer"
call D:\code\RPP\scripts\windows\rpp_env.bat
set "RPV_ONLY="
title RPV process 1.1.4 %*
cd /d "%TR%"
:again
python "%TR%\rpv_process5.py" %*
if not errorlevel 1 goto ended
echo %DATE% %TIME% rpv_process5.py ended with an error - starting it again in 60 seconds (close the window to stop)
>> "%TR%\rpv_process_restarts.txt" echo %DATE% %TIME% rpv_process5 %* restarted after an error
ping -n 61 127.0.0.1 >nul
goto again
:ended
echo rpv_process5 ended
pause
