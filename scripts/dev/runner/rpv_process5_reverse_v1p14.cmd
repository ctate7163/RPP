@echo off
rem D:\rover_blocks\_transfer\rpv_process5_reverse_v1p14.cmd (11 Dec 2026, RPP 1.1.4).  Christian, 15:54: "Put the rpv
rem reverse chronological run at the end of the special queue."  rpv_process5.py reverse once: the chronological list
rem from its last station backward, on the newest rpp_v1p14_*.bundle, with upload; checkout D:\code\RPP_rpv14b.  It
rem shares the state and the claims with the forward runner (rpv_process4/5): a station the other one made on the same
rem bundle (or on bundle q) is skipped, and none is made twice at once.  Ends when no station is left for it, so the
rem queue goes on afterwards.  No pause: it runs inside the queue.
setlocal
set "TR=D:\rover_blocks\_transfer"
call D:\code\RPP\scripts\windows\rpp_env.bat
set "RPV_ONLY="
cd /d "%TR%"
python "%TR%\rpv_process5.py" reverse once %*
exit /b %errorlevel%
