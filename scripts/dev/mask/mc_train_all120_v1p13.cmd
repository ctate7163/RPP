@echo off
rem D:\rover_blocks\_transfer\mc_train_all120_v1p13.cmd (11 Dec 2026, RPP 1.1.3.dev18).  Christian, 13:59: "we now have
rem 120 high quality multi-class masks in D:\masks\masks_multi-class_v1\exports.  Write task for the special queue that
rem uses it to train a multi head model starting from mask_v5.2.  For some reason the mast boom class is not training."
rem   1  convert the three CVAT exports (tasks 1-3; frames found in the v1/v2/v3 manifests) with the classes drawn in a
rem      fixed order, boom over hardware (rpi drew them in file order: the arm was boom in some frames, hardware in others)
rem   2  init: rpp_mask_v5 (v5.2) with its last layer split into five classes (side = v5.2 exactly)
rem   3  baseline: the side IoU of the init on 60 binary frames
rem   4  train: 16 epochs x 150 steps, held out by sequence (25 %), boom weight x2
rem   5  eval: held-out and fit frames, per camera and per frame (is the Navcam arm found?)
rem Outputs in D:\code\RPP_rpi\runs\mc\all120 only; reads the label sets and masks_training_set_v8; changes neither.
setlocal EnableDelayedExpansion
set "T=D:\rover_blocks\_transfer"
set "CODE=D:\code\RPP_mc"
set "OUT=D:\code\RPP_rpi\runs\mc\all120"
set "EX=D:\masks\masks_multi-class_v1\exports"
set "STATUS=%T%\mc_train_status.txt"
>> "%STATUS%" echo %DATE% %TIME% started
if not exist "%CODE%\.git" git clone -q D:\code\RPP "%CODE%"
git -C "%CODE%" fetch -q "%T%\rpp_v1p13_20261209i.bundle" +v1p13:refs/remotes/bundle/v1p13i >nul 2>&1
git -C "%CODE%" fetch -q "%T%\rpp_v1p13_20261210q.bundle" +v1p13:refs/remotes/bundle/v1p13
git -C "%CODE%" checkout -q -f -B v1p13 refs/remotes/bundle/v1p13
for /f %%h in ('git -C "%CODE%" rev-parse --short HEAD') do set "HEAD=%%h"
>> "%STATUS%" echo %DATE% %TIME% code %HEAD%
findstr /c:"def cmd_convert" "%CODE%\src\rpp_studies\mask_training\multiclass.py" >nul || ( >> "%STATUS%" echo %DATE% %TIME% FAILED: the bundle has no converter ^(older than dev18^) & exit /b 2 )
call "%CODE%\scripts\windows\rpp_env.bat"
set "PYTHONPATH=%CODE%\src"
set "KMP_DUPLICATE_LIB_OK=TRUE"
if not exist "%OUT%" mkdir "%OUT%"
set "M=python -m rpp.mask.multiclass"
set "S=python -m rpp_studies.mask_training.multiclass"
set "Z="
for %%z in ("%EX%\*.zip") do set "Z=!Z! "%%~fz""
%S% convert --export %Z% --sets D:\masks\masks_multi-class_v1 D:\masks\masks_multi-class_v2 D:\masks\masks_multi-class_v3 --train D:\masks\masks_training_set_v8 --out "%OUT%\labels" > "%OUT%\01_convert.json" 2>&1 || ( >> "%STATUS%" echo %DATE% %TIME% FAILED: convert ^(01_convert.json^) & exit /b 1 )
>> "%STATUS%" echo %DATE% %TIME% 1 convert done
%M% init --from rpp_mask_v5 --out "%OUT%\init.pt" > "%OUT%\02_init.json" 2>&1 || ( >> "%STATUS%" echo %DATE% %TIME% FAILED: init & exit /b 1 )
%S% baseline --model "%OUT%\init.pt" --set D:\masks\masks_training_set_v8 --side-frames 60 > "%OUT%\03_baseline.json" 2>&1 || ( >> "%STATUS%" echo %DATE% %TIME% FAILED: baseline & exit /b 1 )
>> "%STATUS%" echo %DATE% %TIME% 2-3 init and baseline done
%S% train --init "%OUT%\init.pt" --hand "%OUT%\labels\labels" --set D:\masks\masks_training_set_v8 --out "%OUT%\model" --epochs 16 --steps 150 --boost boom=2 > "%OUT%\04_train.json" 2>&1 || ( >> "%STATUS%" echo %DATE% %TIME% FAILED: train & exit /b 1 )
>> "%STATUS%" echo %DATE% %TIME% 4 train done
%M% eval --model "%OUT%\model\best.pt" --hand "%OUT%\labels\labels" --images D:\masks\masks_training_set_v8\images --split held > "%OUT%\05_eval_held.json" 2>&1
%M% eval --model "%OUT%\model\best.pt" --hand "%OUT%\labels\labels" --images D:\masks\masks_training_set_v8\images --split fit > "%OUT%\06_eval_fit.json" 2>&1
python -c "import json,sys;[print(f, {k:(v['recall'],v['precision']) for k,v in json.load(open(sys.argv[1]+'\\'+f))['result']['per_class'].items()}) for f in ('05_eval_held.json','06_eval_fit.json')]" "%OUT%" >> "%STATUS%" 2>&1
>> "%STATUS%" echo %DATE% %TIME% done - %OUT%
endlocal
exit /b 0
