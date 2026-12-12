@echo off
rem D:\rover_blocks\_transfer\mask_v6p5s2_v1p14.cmd [EPOCHS]  (11 Dec 2026, RPP 1.1.4.dev4).  Mask v6.5 with the stride-2
rem refinement and two spare outputs (Christian, 19:48: "Add seventh and eighth unspecified classes that we will define
rem in the future ... que a test for it after the 6.5 training") - everything else as v6.5, so the score against v6.5
rem is the stride-2 refinement's (the spares are inert: no label has codes 6 or 7).  About 4.5 h, then scoring.
rem v6.5 itself, for reference:  Christian, 19:19: "define and
rem train a mask v6.5 using the geometry priors that are per pixel and start knowing the ... right rover pointing info ..
rem start with that and then train better ways to predict mask from geometry. Run this on a fresh install of convnext and
rem give extra epochs."  This replaces the 8 Dec v6.5 recipe (queue\0007_mask_v6p5.task.held, never run).
rem Mask v6.5:
rem   start     a fresh ConvNeXt-tiny (ImageNet-22k) and a new decoder; five classes (hardware, boom, rover shadow,
rem             terrain, sky), whose keep side is the binary mask RPP uses
rem   prior     the lookup prior P(masked | camera group, azimuth, elevation) (geo120\prior_table.npz, by sequence fold;
rem             alone a mask IoU of about 0.53 on held-out sequences) ADDED to the output as a log-odds times a learned
rem             scale (starts at 1); the head starts at zero, so at step 0 the model IS the prior and learns what to change
rem   inputs    the per-pixel maps: validity, rays in the rover frame, the prior, antisolar angle and Sun elevation, the
rem             shadow's place on flat ground; the camera group's embedding and log hfov
rem   training  EPOCHS (40; the A/B ran 16 from v5.2) x 150 steps, batch 2, lr 3e-4 (backbone x 0.1), backbone frozen
rem             for the first 2 epochs, boom x 2; the A/B's split: the same 94 fit / 26 held-out hand frames, the same
rem             25 %% of the Navcam and Mastcam-Z sequences out of the side loss
rem   best      by half mean recall on the held-out hand frames + half side IoU on 60 frames
rem   scoring   v5.2, the four geo120 runs, v6.5 and the prior alone on the held-out binary and hand frames
rem About 3.5 h on the GPU for 40 epochs, then 20-30 min scoring.  Outputs in D:\code\RPP_rpi\runs\mc\v6p5 only.
rem A finished step is not run again: start the launcher again after a break.
setlocal EnableDelayedExpansion
set "T=D:\rover_blocks\_transfer"
set "CODE=D:\code\RPP_v65"
set "OLD=D:\code\RPP_rpi\runs\mc\all120"
set "GEO=D:\code\RPP_rpi\runs\mc\geo120"
set "OUT=D:\code\RPP_rpi\runs\mc\v6p5s2"
set "V65=D:\code\RPP_rpi\runs\mc\v6p5"
set "STATUS=%T%\mask_v6p5s2_status.txt"
set "EPOCHS=%~1"
if not defined EPOCHS set "EPOCHS=40"
>> "%STATUS%" echo %DATE% %TIME% started: %EPOCHS% epochs
call :code || exit /b 2
findstr /c:"SPARE_NAMES" "%CODE%\src\rpp\mask\multiclass.py" >nul || ( >> "%STATUS%" echo %DATE% %TIME% FAILED: the bundle has no spare outputs ^(1.1.4.dev4 of 19:55 or later^) & exit /b 2 )
if not exist "%GEO%\prior_table.npz" ( >> "%STATUS%" echo %DATE% %TIME% FAILED: no %GEO%\prior_table.npz & exit /b 1 )
if not exist "%GEO%\geometry\geometry.json" ( >> "%STATUS%" echo %DATE% %TIME% FAILED: no %GEO%\geometry & exit /b 1 )
rem 12 Dec: the first start found no ImageNet weights (the hub download failed and the cache was not tried);
rem "auto" looks in RPP_IMAGENET_WEIGHTS, the checkpoints folders and the HF cache, then downloads, and says where it looked
set "PF=--pretrained-file auto"
if not exist "%OUT%" mkdir "%OUT%"
if not exist "%OUT%\model\report.json" (
  >> "%STATUS%" echo %DATE% %TIME% training !PF!
  python -u -m rpp_studies.mask_training.multiclass train --init "%OLD%\init.pt" --init-imagenet --prior-start --stride2 --spare-classes 2 !PF! ^
    --set D:\masks\masks_training_set_v8 --hand "%OLD%\labels\labels" --holdout-from "%OLD%\model\best.json" --held-binary 0.25 ^
    --geometry "%GEO%\geometry" --geometry-groups rays prior sun ground --prior-table "%GEO%\prior_table.npz" ^
    --epochs %EPOCHS% --steps 150 --boost boom=2 --freeze-epochs 2 --name v6.5s2 --out "%OUT%\model" > "%OUT%\train_v6p5s2.json" 2>&1 || ( >> "%STATUS%" echo %DATE% %TIME% FAILED: training ^(%OUT%\train_v6p5s2.json^) & exit /b 1 )
)
>> "%STATUS%" echo %DATE% %TIME% trained
set "V52="
for /f "delims=" %%v in ('python -c "import json,sys;print(json.load(open(sys.argv[1])).get('init_from') or 'rpp_mask_v5')" "%OLD%\init.json"') do set "V52=%%v"
if not defined V52 set "V52=rpp_mask_v5"
set "M=v5.2=!V52!"
for %%r in (base rays rays_table rays_table_sun_ground) do if exist "%GEO%\%%r\best.pt" set "M=!M! %%r=%GEO%\%%r\best.pt"
if exist "%V65%\model\best.pt" set "M=!M! v6.5=%V65%\model\best.pt"
set "M=!M! v6.5s2=%OUT%\model\best.pt"
python -u -m rpp_studies.mask_training.multiclass score --models !M! prior --reference v5.2 v6.5 ^
  --set D:\masks\masks_training_set_v8 --hand "%OLD%\labels\labels" --holdout-from "%OLD%\model\best.json" --held-binary 0.25 ^
  --geometry "%GEO%\geometry" --prior-table "%GEO%\prior_table.npz" --out "%OUT%\score\summary.md" > "%OUT%\score.json" 2>&1 || ( >> "%STATUS%" echo %DATE% %TIME% FAILED: score ^(%OUT%\score.json^) & exit /b 1 )
type "%OUT%\score.json" >> "%STATUS%"
>> "%STATUS%" echo %DATE% %TIME% done - %OUT%\score\summary.md and %OUT%\model\report.json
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
call "%CODE%\scripts\windows\rpp_env.bat"
set "PYTHONPATH=%CODE%\src"
set "KMP_DUPLICATE_LIB_OK=TRUE"
exit /b 0
