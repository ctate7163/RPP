@echo off
rem D:\rover_blocks\_transfer\zcam_repeat_scale_v1p12.cmd (copy of scripts\dev\pf3; 8 Dec 2026, z118; Christian 12:17:
rem "how can we judge ZCAM08530/08538 and really know if it is better on the high or low state? can we comb through all
rem the aligned blocks to find other instances?").
rem Every aligned block's Mastcam-Z frames taken twice from the same spot with the same pointing and zoom: the image
rem scale between the two frames is the ratio of their focal lengths (no block, law or gauge in it), about 0 in the
rem same backlash state and about one step (-0.5 to -0.8 %%) across states.  Compared with the low-backlash lists.
rem Reads only.  Out: D:\rover_blocks_f3\camera_analysis\zcam_repeat_scale_20261208 (report.md, sequence_pairs.csv,
rem repeat_pairs.csv); report copied to D:\code\RPP\Claude outputs.  Minutes to an hour (6 processes).
setlocal
set "T=D:\rover_blocks\_transfer"
set "CODE=D:\code\RPP_tests"
set "OUT=D:\rover_blocks_f3\camera_analysis\zcam_repeat_scale_20261208"
set "NB="
for /f "delims=" %%b in ('dir /b /a-d /o-d "%T%\ods_rpp_v1p10_*.bundle" 2^>nul') do if not defined NB set "NB=%%b"
if not exist "%CODE%\.git" git clone -q D:\code\RPP "%CODE%"
git -C "%CODE%" fetch -q "%T%\%NB%" +v1p10:refs/remotes/bundle/v1p10
git -C "%CODE%" checkout -q -f -B v1p10 refs/remotes/bundle/v1p10
if not exist "%CODE%\scripts\dev\pf3\zcam_repeat_scale.py" ( echo %NB% is older than z118 & pause & exit /b 2 )
call "%CODE%\scripts\windows\rpp_env.bat"
set "PYTHONPATH=%CODE%\src"
if not exist "%OUT%" mkdir "%OUT%"
echo Mastcam-Z repeat-frame scale over every aligned block - %OUT%
python "%CODE%\scripts\dev\pf3\zcam_repeat_scale.py" --root D:\rover_blocks_f3 --found D:\rover_blocks_f3\zcam_low_backlash_found.csv --pf3 D:\rover_blocks_f3\camera_analysis\pf3 --out "%OUT%" --workers 6 > "%OUT%\log.txt" 2>&1
echo exit %errorlevel%
type "%OUT%\log.txt" | more
if not exist "D:\code\RPP\Claude outputs" mkdir "D:\code\RPP\Claude outputs"
copy /y "%OUT%\report.md" "D:\code\RPP\Claude outputs\zcam_repeat_scale_20261208.md" >nul 2>&1
pause
endlocal
