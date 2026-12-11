@echo off
rem D:\rover_blocks\_transfer\rpv_only_rockytop_belva_v1p14.cmd (11 Dec 2026, RPP 1.1.4).  The Rockytop and Belva Crater
rem stations of special-queue task 0012 on the newest rpp_v1p14_*.bundle (rpv_process4.py with RPV_ONLY): those already
rem made on bundle q of 1.1.3 are skipped, the rest are made, with upload.  Ends when the list is done.
setlocal
set "TR=D:\rover_blocks\_transfer"
call D:\code\RPP\scripts\windows\rpp_env.bat
set "RPV_ONLY=Sol0461,Sol0474,Sol0477,Sol0502,Sol0484_Z34,Sol0518_Z34,Sol0784,Sol0797,Sol0816,Sol0789_Z34,Sol0805_Z34,Sol0817_Z34"
cd /d "%TR%"
python "%TR%\rpv_process4.py" %*
exit /b %errorlevel%
