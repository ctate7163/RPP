@echo off
rem D:\rover_blocks\_transfer\upload_mask_v6_v1p13.cmd (copy of scripts\dev\mask; 8 Dec 2026, RPP 1.1.3.dev3, bundle c).
rem Christian, 8 Dec 13:43: "the mask_v6.4 should be the new promoted model and added to hugging face with a model card".
rem rpp_mask_v6 = the v6.4 run (D:\code\RPP_mask\checkpoints\convnext_tiny_s4_seg_20261208_v6p4.pt).  Steps:
rem   1. the newest rpp_v1p13_*.bundle in D:\code\RPP_mask13 (its models.json has rpp_mask_v6 and its SHA-256)
rem   2. the checkpoint exported to D:\code\RPP_mask\checkpoints\rpp_mask_convnext_tiny_s4_v6.safetensors; its SHA-256
rem      must be the registry's (48f6bdac..., made in the build session from the same checkpoint).  If it is not,
rem      NOTHING is uploaded: send D:\rover_blocks\_transfer\upload_mask_v6_log.txt back
rem   3. the Hugging Face login checked (a WRITE token of ctate7163 is asked for if needed)
rem   4. the file uploaded to ctate7163/rpp-mask, then the model card (docs\hf_model_card.md) as README.md
rem   5. downloaded again and checked; models.json ("released": true) copied to
rem      D:\rover_blocks\_transfer\models_json_after_upload_v6.json - it goes into the next bundle
rem   D:\rover_blocks\_transfer\upload_mask_v6_v1p13.cmd dry     steps 1 and 2 only: nothing leaves the PC
rem The name is permanent: a file once public under rpp_mask_v6 is never replaced.  A later model (v6.5) gets a
rem new name.
set "CODE=D:\code\RPP_mask13"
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
set "CK=D:\code\RPP_mask\checkpoints"
set "RPP_CHECKPOINTS=%CK%"
set "LOG=%T%\upload_mask_v6_log.txt"
echo ==== %DATE% %TIME% %NB% (%HEAD%) %1 >> "%LOG%"
python -c "from rpp.mask.hub import load_registry as L; e = L()['models']['rpp_mask_v6']; assert e['sha256']" || ( echo %NB% has no rpp_mask_v6: older than bundle c & pause & exit /b 2 )
if not exist "%CK%\convnext_tiny_s4_seg_20261208_v6p4.pt" ( echo no v6.4 checkpoint in %CK% & pause & exit /b 2 )
python -c "import sys; from rpp.mask import hub; i = hub.export_safetensors(r'%CK%\convnext_tiny_s4_seg_20261208_v6p4.pt', name='rpp_mask_v6'); e = hub.load_registry()['models']['rpp_mask_v6']; print('export', i); print('registry', e['sha256'], e['bytes']); sys.exit(0 if (i['sha256'], i['bytes']) == (e['sha256'], e['bytes']) else 3)" >> "%LOG%" 2>&1
if errorlevel 1 ( type "%LOG%" & echo. & echo The export is not the registry's file - nothing uploaded.  Send %LOG% back. & pause & exit /b 3 )
echo export: the SHA-256 is the registry's
if /i "%~1"=="dry" ( echo dry run: nothing uploaded & type "%LOG%" & pause & exit /b 0 )
python -c "import huggingface_hub" 2>nul || python -m pip install -q "huggingface_hub>=0.24" || ( echo could not install huggingface_hub & pause & exit /b 1 )
python -c "from huggingface_hub import HfApi; print('Hugging Face login:', HfApi().whoami()['name'])" 2>nul
if errorlevel 1 (
  echo Not logged in to Hugging Face: paste a WRITE token of ctate7163 ^(https://huggingface.co/settings/tokens^)
  python -c "from huggingface_hub import login; login()" || ( pause & exit /b 1 )
)
set "RC=0"
python -m rpp_studies.mask_training.release_mask_model upload rpp_mask_v6 >> "%LOG%" 2>&1 || ( echo the upload failed - see %LOG% & set "RC=1" )
if "%RC%"=="0" python -m rpp_studies.mask_training.release_mask_model verify rpp_mask_v6 >> "%LOG%" 2>&1 || set "RC=1"
copy /y "%CODE%\src\rpp\data\models.json" "%T%\models_json_after_upload_v6.json" >nul
echo ==== %DATE% %TIME% exit %RC% >> "%LOG%"
type "%LOG%"
echo exit %RC% - https://huggingface.co/ctate7163/rpp-mask ; %T%\models_json_after_upload_v6.json
pause
exit /b %RC%
