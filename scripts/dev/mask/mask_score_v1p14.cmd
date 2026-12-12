@echo off
rem D:\rover_blocks\_transfer\mask_score_v1p14.cmd  (11 Dec 2026, RPP 1.1.4.dev4).  Christian, 19:19: score v5.2 on the same
rem frames as the geometry A/B, with a paired per-frame comparison.
rem   models   v5.2 (the binary mask in use: all120's init card names it), the four geo120 runs (best.pt), the lookup
rem            prior alone (keep where P(masked) < 0.5)
rem   frames   the 797 held-out binary frames and the 26 held-out hand frames of the A/B's split (no model trained on them)
rem   result   D:\code\RPP_rpi\runs\mc\geo120\score\summary.md (+ .json, per-frame .csv): pooled side IoU, by camera,
rem            each model minus v5.2 with a 95 %% interval from resampling whole sequences, frames won / lost
rem Reads only; about 20-30 min of GPU.  Code: the newest rpp_v1p14_*.bundle in its own checkout D:\code\RPP_v65.
setlocal EnableDelayedExpansion
set "T=D:\rover_blocks\_transfer"
set "CODE=D:\code\RPP_v65"
set "OLD=D:\code\RPP_rpi\runs\mc\all120"
set "GEO=D:\code\RPP_rpi\runs\mc\geo120"
set "OUT=%GEO%\score"
set "STATUS=%T%\mask_score_status.txt"
>> "%STATUS%" echo %DATE% %TIME% started
call :code || exit /b 2
set "V52="
for /f "delims=" %%v in ('python -c "import json,sys;print(json.load(open(sys.argv[1])).get('init_from') or 'rpp_mask_v5')" "%OLD%\init.json"') do set "V52=%%v"
if not defined V52 set "V52=rpp_mask_v5"
>> "%STATUS%" echo %DATE% %TIME% v5.2: !V52!
set "M=v5.2=!V52!"
for %%r in (base rays rays_table rays_table_sun_ground) do if exist "%GEO%\%%r\best.pt" set "M=!M! %%r=%GEO%\%%r\best.pt"
python -u -m rpp_studies.mask_training.multiclass score --models !M! prior --reference v5.2 ^
  --set D:\masks\masks_training_set_v8 --hand "%OLD%\labels\labels" --holdout-from "%OLD%\model\best.json" --held-binary 0.25 ^
  --geometry "%GEO%\geometry" --prior-table "%GEO%\prior_table.npz" --out "%OUT%\summary.md" > "%GEO%\08_score.json" 2>&1 || ( >> "%STATUS%" echo %DATE% %TIME% FAILED: score ^(%GEO%\08_score.json^) & exit /b 1 )
type "%GEO%\08_score.json" >> "%STATUS%"
>> "%STATUS%" echo %DATE% %TIME% done - %OUT%\summary.md
endlocal
exit /b 0

:code
set "NB="
for /f "delims=" %%b in ('dir /b /a-d /o-d "%T%\rpp_v1p14_*.bundle" 2^>nul') do if not defined NB set "NB=%%b"
if not defined NB ( >> "%STATUS%" echo %DATE% %TIME% FAILED: no rpp_v1p14 bundle & exit /b 2 )
if not exist "%CODE%\.git" git clone -q D:\code\RPP "%CODE%"
git -C "%CODE%" fetch -q "%T%\%NB%" +v1p14:refs/remotes/bundle/v1p14 || ( >> "%STATUS%" echo %DATE% %TIME% FAILED: %NB% could not be fetched & exit /b 2 )
git -C "%CODE%" checkout -q -f -B v1p14 refs/remotes/bundle/v1p14
for /f %%h in ('git -C "%CODE%" rev-parse --short HEAD') do >> "%STATUS%" echo %DATE% %TIME% code %NB% %%h
findstr /c:"def cmd_score" "%CODE%\src\rpp_studies\mask_training\multiclass.py" >nul || ( >> "%STATUS%" echo %DATE% %TIME% FAILED: the bundle has no score command & exit /b 2 )
call "%CODE%\scripts\windows\rpp_env.bat"
set "PYTHONPATH=%CODE%\src"
set "KMP_DUPLICATE_LIB_OK=TRUE"
exit /b 0
