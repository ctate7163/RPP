@echo off
rem D:\rover_blocks\_transfer\mc_train_geo_v1p14.cmd [EPOCHS]  (11 Dec 2026, RPP 1.1.4.dev0).  Christian, 15:00: "add geometry
rem to the next mc_train ... Comparison. Use the same split as the epoch-8 model, taken from its card's held_out_frames,
rem and the same epoch count. Run: baseline, rays, rays plus table, and rays plus table plus sun/ground."
rem   1  geometry: every frame's per-pixel geometry from its PDS label (valid, rays, moment, Sun, shadow coordinates)
rem   2  prior: the lookup table P(masked | camera group, az, el) by sequence fold, without any held-out sequence
rem   3  four trainings from the SAME init as all120 (v5.2 with its last layer split), the SAME held-out hand frames
rem      (all120\model\best.json), 25 %% of the Navcam and Mastcam-Z binary sequences held out of the side loss:
rem        base                     no geometry
rem        rays                     valid + ray, camera embedding
rem        rays_table               + the lookup prior
rem        rays_table_sun_ground    + antisolar angle, Sun elevation, shadow coordinates on flat ground
rem   4  compare: summary.md - recall / precision per class and camera, side IoU on the held-out binary frames
rem EPOCHS: 16 by default for all four (all120 was set to 16 and stopped at 9; its best was epoch 8).
rem A finished step is not run again (its output is there): start the launcher again after a break.
rem Outputs in D:\code\RPP_rpi\runs\mc\geo120 only; reads all120 and masks_training_set_v8; changes neither.
setlocal EnableDelayedExpansion
set "T=D:\rover_blocks\_transfer"
set "CODE=D:\code\RPP_mc"
set "OLD=D:\code\RPP_rpi\runs\mc\all120"
set "OUT=D:\code\RPP_rpi\runs\mc\geo120"
set "SET=D:\masks\masks_training_set_v8"
set "STATUS=%T%\mc_train_geo_status.txt"
set "EPOCHS=%~1"
if not defined EPOCHS set "EPOCHS=16"
>> "%STATUS%" echo %DATE% %TIME% started: %EPOCHS% epochs
set "NB="
for /f "delims=" %%b in ('dir /b /a-d /o-d "%T%\rpp_v1p14_*.bundle" 2^>nul') do if not defined NB set "NB=%%b"
if not defined NB ( >> "%STATUS%" echo %DATE% %TIME% FAILED: no rpp_v1p14 bundle in %T% & exit /b 2 )
if not exist "%CODE%\.git" git clone -q D:\code\RPP "%CODE%"
git -C "%CODE%" fetch -q "%T%\%NB%" +v1p14:refs/remotes/bundle/v1p14 || ( >> "%STATUS%" echo %DATE% %TIME% FAILED: %NB% could not be fetched ^(D:\code\RPP needs main at 5710a4e or later^) & exit /b 2 )
git -C "%CODE%" checkout -q -f -B v1p14 refs/remotes/bundle/v1p14
for /f %%h in ('git -C "%CODE%" rev-parse --short HEAD') do set "HEAD=%%h"
>> "%STATUS%" echo %DATE% %TIME% code %NB% %HEAD%
findstr /c:"def cmd_prior" "%CODE%\src\rpp_studies\mask_training\multiclass.py" >nul || ( >> "%STATUS%" echo %DATE% %TIME% FAILED: the bundle has no geometry trainer & exit /b 2 )
call "%CODE%\scripts\windows\rpp_env.bat"
set "PYTHONPATH=%CODE%\src"
set "KMP_DUPLICATE_LIB_OK=TRUE"
if not defined RPP_PDS set "RPP_PDS=D:\data\m2020"
set "HAND=%OLD%\labels\labels"
set "CARD=%OLD%\model\best.json"
if not exist "%HAND%" ( >> "%STATUS%" echo %DATE% %TIME% FAILED: no label maps in %HAND% & exit /b 1 )
if not exist "%CARD%" ( >> "%STATUS%" echo %DATE% %TIME% FAILED: no %CARD% ^(the split^) & exit /b 1 )
if not exist "%OLD%\init.pt" ( >> "%STATUS%" echo %DATE% %TIME% FAILED: no %OLD%\init.pt & exit /b 1 )
if not exist "%OUT%" mkdir "%OUT%"
set "S=python -u -m rpp_studies.mask_training.multiclass"
set "G=%OUT%\geometry"
if not exist "%G%\geometry.json" (
  %S% geometry --set "%SET%" --pds "%RPP_PDS%" --msl D:\data\msl --out "%G%" --workers 6 > "%OUT%\01_geometry.json" 2>&1 || ( >> "%STATUS%" echo %DATE% %TIME% FAILED: geometry ^(01_geometry.json^) & exit /b 1 )
)
python -c "import json,sys;r=json.load(open(sys.argv[1]))['rows'];nz=[x for x in r if x.get('group') in ('NL','NR','ZL','ZR')];ok=sum(x.get('valid_share',0)>0.5 for x in nz);print('geometry:',len(r),'frames;',ok,'of',len(nz),'Navcam and Mastcam-Z frames have rays');sys.exit(0 if nz and ok>=0.9*len(nz) else 3)" "%G%\geometry.json" >> "%STATUS%" 2>&1 || ( >> "%STATUS%" echo %DATE% %TIME% FAILED: under 90 %% of the Navcam and Mastcam-Z frames got rays from their labels - nothing trained ^(%G%\geometry.json^) & exit /b 1 )
>> "%STATUS%" echo %DATE% %TIME% 1 geometry done
set "SPLIT=--set %SET% --hand %HAND% --holdout-from %CARD% --held-binary 0.25"
if not exist "%OUT%\prior_table.npz" (
  %S% prior %SPLIT% --geometry "%G%" --out "%OUT%\prior_table.npz" --workers 6 > "%OUT%\02_prior.json" 2>&1 || ( >> "%STATUS%" echo %DATE% %TIME% FAILED: prior ^(02_prior.json^) & exit /b 1 )
)
>> "%STATUS%" echo %DATE% %TIME% 2 prior table done
set "TRAIN=%S% train --init %OLD%\init.pt %SPLIT% --epochs %EPOCHS% --steps 150 --boost boom=2"
call :run base
if errorlevel 1 exit /b 1
call :run rays --geometry "%G%" --geometry-groups rays
if errorlevel 1 exit /b 1
call :run rays_table --geometry "%G%" --geometry-groups rays prior --prior-table "%OUT%\prior_table.npz"
if errorlevel 1 exit /b 1
call :run rays_table_sun_ground --geometry "%G%" --geometry-groups rays prior sun ground --prior-table "%OUT%\prior_table.npz"
if errorlevel 1 exit /b 1
%S% compare --runs "%OUT%\base" "%OUT%\rays" "%OUT%\rays_table" "%OUT%\rays_table_sun_ground" --out "%OUT%\summary.md" > "%OUT%\07_compare.json" 2>&1
type "%OUT%\07_compare.json" >> "%STATUS%"
>> "%STATUS%" echo %DATE% %TIME% done - %OUT%\summary.md
endlocal
exit /b 0

:run
set "V=%~1"
if exist "%OUT%\%V%\report.json" ( >> "%STATUS%" echo %DATE% %TIME% %V%: already done & exit /b 0 )
set "ARGS="
:more
shift
if "%~1"=="" goto go
set "ARGS=!ARGS! %1"
goto more
:go
>> "%STATUS%" echo %DATE% %TIME% %V%: training
%TRAIN% --out "%OUT%\%V%" --name %V% !ARGS! > "%OUT%\train_%V%.json" 2>&1 || ( >> "%STATUS%" echo %DATE% %TIME% FAILED: %V% ^(train_%V%.json^) & exit /b 1 )
>> "%STATUS%" echo %DATE% %TIME% %V%: done
exit /b 0
