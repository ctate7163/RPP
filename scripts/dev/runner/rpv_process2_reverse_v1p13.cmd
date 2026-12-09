@echo off
rem D:\rover_blocks\_transfer\rpv_process2_reverse_v1p13.cmd (9 Dec 2026).  Starts rpv_process2.py reverse in a loop: the last block first, in reverse chronological order (a second launcher beside the first).
rem Christian, 11:00: after a major change in the build methods, the six on the short list, then OEB in chronological
rem order; a second launcher goes from the last block in reverse chronological order.  Both share the station list,
rem the state and the stop file; neither takes a station the other is making.  Close the window to stop.
setlocal
set "TR=D:\rover_blocks\_transfer"
call D:\code\RPP\scripts\windows\rpp_env.bat
title RPV process 1.1.3 (reverse chronological)
cd /d "%TR%"
:again
python "%TR%\rpv_process2.py" reverse %*
if not errorlevel 1 goto ended
echo %DATE% %TIME% rpv_process2.py ended with an error - starting it again in 60 seconds (close the window to stop)
>> "%TR%\rpv_process_restarts.txt" echo %DATE% %TIME% rpv_process2 reverse restarted after an error
ping -n 61 127.0.0.1 >nul
goto again
:ended
echo rpv_process2 ended
pause
