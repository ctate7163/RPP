@echo off
rem D:\rover_blocks\_transfer\cmod_build_check_v1p13.cmd (copy of scripts\dev\pf3; 8 Dec 2026, RPP 1.1.3.dev4, bundle d).
rem "rpp cmod build" on real products with the camera models IN USE on this PC (RPP_CMODS: the promoted pf3 set):
rem   1. the newest rpp_v1p13_*.bundle in its own checkout (D:\code\RPP_cmod13)
rem   2. rpp cmods status (which models are in use, and how they differ from the package copy)
rem   3. rpp cmod build on six sol 464 products (Mastcam-Z 34 and 110 mm, both eyes; Navcam left and right)
rem      -> D:\code\RPP\Claude outputs\cmod_build_20261208\<product>.cahvor and .cahvor.json
rem   4. the model files in use copied to D:\rover_blocks\_transfer\cmods_in_use_20261208, so that the pf3 set can
rem      be shipped in the package (the package still has the models of 20 Oct to 16 Nov)
rem Seconds.  Reads labels only; changes no model and no block.
rem More products:  D:\rover_blocks\_transfer\cmod_build_check_v1p13.cmd D:\path\one.IMG D:\path\two.IMG
set "CODE=D:\code\RPP_cmod13"
setlocal EnableDelayedExpansion
set "T=D:\rover_blocks\_transfer"
set "NB="
for /f "delims=" %%b in ('dir /b /a-d /o-d "%T%\rpp_v1p13_*.bundle" 2^>nul') do if not defined NB set "NB=%%b"
if not defined NB ( echo no rpp_v1p13_*.bundle in %T% & pause & exit /b 2 )
if not exist "%CODE%\.git" git clone -q D:\code\RPP "%CODE%"
if not exist "%CODE%\.git" ( echo could not clone D:\code\RPP to %CODE% & pause & exit /b 2 )
git -C "%CODE%" fetch -q "%T%\%NB%" +v1p13:refs/remotes/bundle/v1p13
if errorlevel 1 ( echo fetch of %NB% failed & pause & exit /b 2 )
git -C "%CODE%" checkout -q -f -B v1p13 refs/remotes/bundle/v1p13
for /f %%h in ('git -C "%CODE%" rev-parse --short HEAD') do set "HEAD=%%h"
echo code %NB% (%HEAD%) in %CODE%
call "%CODE%\scripts\windows\rpp_env.bat"
set "PYTHONPATH=%CODE%\src"
cd /d "%CODE%"
set "OUT=D:\code\RPP\Claude outputs\cmod_build_20261208"
if not exist "%OUT%" mkdir "%OUT%"
python -c "import rpp.cmod_build" || ( echo %NB% is older than bundle d & pause & exit /b 2 )
python -m rpp cmods status > "%OUT%\cmods_status.txt" 2>&1
type "%OUT%\cmods_status.txt"
set "Z=D:\data\m2020\zcam\00464"
set "N=D:\data\m2020\datadrive\00464\ids\rdr\ncam"
if not "%~1"=="" (
  python -m rpp cmod build %* --out "%OUT%" --json
) else (
  python -m rpp cmod build "%Z%\ZL0_0464_0708130229_159RAD_N0260630ZCAM03381_0340LMA01.IMG" "%Z%\ZR0_0464_0708130229_159RAD_N0260630ZCAM03381_0340LMA01.IMG" "%Z%\ZL0_0464_0708129920_910RAD_N0260630ZCAM03380_1100LMA01.IMG" "%Z%\ZR0_0464_0708130007_910RAD_N0260630ZCAM03380_1100LMA01.IMG" "%N%\NLF_0464_0708136209_896RAD_N0260694NCAM00301_0A0295J01.IMG" "%N%\NRF_0464_0708136209_896RAD_N0260694NCAM00301_0A0295J01.IMG" --out "%OUT%" --json
)
echo exit %ERRORLEVEL%
set "CM="
for /f "delims=" %%d in ('python -c "from rpp.paths import cmods_dir; print(cmods_dir())"') do set "CM=%%d"
if defined CM (
  echo models in use: %CM%
  robocopy "%CM%" "%T%\cmods_in_use_20261208" *.json CHANGES.md README.md /njh /njs /nfl /ndl >nul
  echo copied to %T%\cmods_in_use_20261208
)
echo.
echo the files: %OUT%
pause
