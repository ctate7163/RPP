@echo off
rem D:\rover_blocks\_transfer\rpv_only_rockytop_belva_v1p13.cmd (11 Dec 2026).  Christian, 13:26: "put rpv in the special
rem queue to just run just rockytop and belva crater."  rpv_process3.py on the Rockytop and Belva Crater stations only
rem (Navcam stations before the Mastcam-Z ones of their stop), on the newest rpp_v1p13_*.bundle, with upload.  A station
rem another runner already made on the same bundle is skipped; none is made twice at once (claims).  Ends when done.
setlocal
set "TR=D:\rover_blocks\_transfer"
call D:\code\RPP\scripts\windows\rpp_env.bat
set "RPV_ONLY=Sol0461,Sol0474,Sol0477,Sol0502,Sol0484_Z34,Sol0518_Z34,Sol0784,Sol0797,Sol0816,Sol0789_Z34,Sol0805_Z34,Sol0817_Z34"
cd /d "%TR%"
python "%TR%\rpv_process3.py" %*
exit /b %errorlevel%
