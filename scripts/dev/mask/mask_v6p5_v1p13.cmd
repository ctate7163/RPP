@echo off
rem D:\rover_blocks\_transfer\mask_v6p5_v1p13.cmd (copy of scripts\dev\mask; 8 Dec 2026, RPP 1.1.3.dev3, bundle c).
rem Christian, 8 Dec 13:47: "add the 479 withheld frames back into the training set. Prepare a run for v6.5 using 15
rem epochs. judge mask_v3 with the other models."
rem Mask v6.5 = v6.4's recipe with the frozen 479 in training:
rem   start     the pretrained ConvNeXt-tiny (ImageNet-22k), as v6.4
rem   frames    v6.4's 4,948 + the 479 of D:\masks\frozen_test_list.txt (those on the exclude list stay out)
rem   images    D:\masks\experiments\mask_v6p2\dataset (today's pipeline, no opposition correction), whole frames
rem   geometry  version 3; the table is made again and now has validation set v2's frames too (v6.4's scoring gave
rem             179 of the 269 v2 frames the file-name entries only)
rem   training  lr 5e-5, 15 epochs, every epoch kept; backbone unfrozen in steps: epochs 1-2 decoder and head only,
rem             3-4 + stage 3, 5-6 + stage 2, 7-15 everything (v6.4: 1-3, 4-6, 7-9, 10-20)
rem   checkpoint  the LAST epoch: nothing is held out to pick one on (v6.4's held-out IoU was flat from epoch 13)
rem   scores    validation set v2 (the only fair test now) and the 479 (seen by v6.5): v5.2, v6.1, v3, v6.4, v6.5
rem The code is the newest rpp_v1p13_*.bundle in its own checkout (D:\code\RPP_mask13); D:\code\RPP_mask is not
rem touched, new checkpoints go beside the other v6 runs (D:\code\RPP_mask\checkpoints).
rem Time: about 3 h training and 1 h scoring.  Result: D:\masks\experiments\mask_v6p5\summary.md
rem After cleaning v2's new masks:  D:\rover_blocks\_transfer\mask_v6p5_v1p13.cmd --redo score summary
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
set "RPP_CHECKPOINTS=D:\code\RPP_mask\checkpoints"
if defined RPP_TRAIN_PYTHON for %%P in ("%RPP_TRAIN_PYTHON%") do set "PATH=%%~dpP;%PATH%"
python -c "import torch,sys; ok=torch.cuda.is_available(); print('CUDA:', ok, torch.cuda.get_device_name(0) if ok else ''); sys.exit(0 if ok else 1)" || ( echo No CUDA torch in this Python: set RPP_TRAIN_PYTHON & pause & exit /b 1 )
python -c "from rpp_studies.mask_training.train import TrainConfig; assert hasattr(TrainConfig(), 'train_on_held_out')" || ( echo %NB% is older than bundle c & pause & exit /b 2 )
title mask v6.5
python -u -m rpp_studies.mask_training.mask_run --out D:\masks\experiments\mask_v6p5 --tag v6p5 --val v2 ^
  --dataset D:\masks\experiments\mask_v6p2\dataset --init-from imagenet --lr 5e-5 --epochs 15 ^
  --unfreeze "1:none,3:stages_3,5:stages_2,7:all" --train-on-frozen ^
  --compare "v6.4=D:\code\RPP_mask\checkpoints\convnext_tiny_s4_seg_20261208_v6p4.pt" %*
set "RC=%ERRORLEVEL%"
if not exist "D:\code\RPP\Claude outputs" mkdir "D:\code\RPP\Claude outputs"
copy /y "D:\masks\experiments\mask_v6p5\summary.md" "D:\code\RPP\Claude outputs\mask_v6p5_summary.md" >nul 2>&1
echo exit %RC% - D:\masks\experiments\mask_v6p5\summary.md
pause
exit /b %RC%
