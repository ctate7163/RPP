@echo off
rem D:\rover_blocks\_transfer\rpv_start_when_go_v1p13.cmd (10 Dec 2026).
rem Christian 16:26: "could you start it when this test is done?"  Claude cannot open a window on the PC, so this one
rem waits: started by Christian now, it does nothing until Claude has read the second test round and writes
rem   D:\rover_blocks\_transfer\rpv_go_20261210.txt
rem (after putting the final bundle, rpp_v1p13_20261210q.bundle, into _transfer).  Then it starts the usual forward run,
rem rpv_process2_v1p13.cmd: the short list, then OEB onward.  Starting rpv_process2_v1p13.cmd directly now would go on
rem with bundle i at Sol0369_Z34 (the old surface) for up to 2.7 hours before it took the new bundle.
rem Close the window to cancel.  If the test does not pass, Claude writes no go file and says why.
setlocal
set "TR=D:\rover_blocks\_transfer"
set "GO=%TR%\rpv_go_20261210.txt"
title RPV: waiting for Claude's go
echo %DATE% %TIME% waiting for %GO%
>> "%TR%\rpv_process_status.txt" echo %DATE% %TIME% rpv_start_when_go: waiting for %GO%
:wait
if exist "%GO%" goto go
ping -n 31 127.0.0.1 >nul
goto wait
:go
if not exist "%TR%\rpp_v1p13_20261210q.bundle" ( echo the go file is there but not rpp_v1p13_20261210q.bundle - not started & pause & exit /b 2 )
echo %DATE% %TIME% go - starting rpv_process2_v1p13.cmd
>> "%TR%\rpv_process_status.txt" echo %DATE% %TIME% rpv_start_when_go: go
call "%TR%\rpv_process2_v1p13.cmd" %*
