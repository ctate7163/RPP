@echo off
rem D:\rover_blocks\_transfer\rpp_queue_v1p13.cmd (8 Dec 2026, RPP 1.1.3).  Starts rpp_queue.py of the transfer folder in a loop:
rem if the script ends with an error it is started again after a minute; it ends for good when its stop file says so
rem or when this window is closed.  What it does and its files: the first lines of rpp_queue.py.
rem Safe to start before the code it waits for is there, and safe to start again after a crash or a restart of the PC.
setlocal
set "TR=D:\rover_blocks\_transfer"
call D:\code\RPP\scripts\windows\rpp_env.bat
title RPP task queue
cd /d "%TR%"
:again
python "%TR%\rpp_queue.py" %*
if not errorlevel 1 goto ended
echo %DATE% %TIME% rpp_queue.py ended with an error - starting it again in 60 seconds (close the window to stop)
>> "%TR%\rpp_queue_restarts.txt" echo %DATE% %TIME% restarted after an error
timeout /t 60 /nobreak >nul
goto again
:ended
echo rpp_queue ended
pause
