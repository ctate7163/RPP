@echo off
rem deck_priorda_v1p13.cmd (9 Dec 2026; Christian, 09:53: "add special test for a prior depth everything run with sfm
rem sparse points to get a better 3d model of the deck wires").
rem Runs scripts\dev\rover_model_study\added_hardware.py with --depth priorda: every deck pair's depth from Prior Depth
rem Anything (ICLR 2026, Apache-2.0) with a SPARSE metric prior - the block's SfM points the frame observes, the pair's
rem own SIFT stereo points where the block has too few on the rover, and the surveyed targets and VFs in view - then
rem the voting, carving and meshing of z59.  A pair it fails on keeps SGBM; the log's last line says how many were PDA.
rem Writes NEW files only (the package's added-hardware data is not touched):
rem   D:\rover_blocks_f3\rover_hardware_priorda\added_priorda.npz         the cable and connector shapes
rem   D:\rover_blocks_f3\rover_hardware_priorda\pics\*_priorda.jpg         picture, SGBM, prior points, result, model
rem   D:\rover_blocks_f3\rover_hardware_priorda\deck_priorda_log.txt
rem   D:\rover_blocks\_transfer\deck_priorda_status.txt                    a line per step (what Claude reads)
rem   deck_priorda_v1p13.cmd [sift|deck|deckjoint] [stations...]   deckjoint: pf3 D6's deck joint points;   sift: the pairs' SIFT points only as the prior; deck: the
rem   rover-deck block's points (D:\rover_blocks_f3\mars2020_sol_0009_rover_deck_zcam, after align_rover_deck_v1p13.cmd)
rem   stations default: Sol0052 Sol0474 Sol1965 Sol2022 Sol0477 (Sol0477 held out of the shapes, a check)
rem Environment: D:\code\deck_depth\venv (PromptDA's, torch with CUDA); Prior Depth Anything goes in with --no-deps; if
rem the torch_cluster wheel for that torch cannot be had, a stand-in (torch_cluster_shim.py, chunked cdist) is used.
setlocal EnableDelayedExpansion
set "T=D:\rover_blocks\_transfer"
set "DD=D:\code\deck_depth"
set "CODE=D:\code\RPP_deck"
set "OUT=D:\rover_blocks_f3\rover_hardware_priorda"
set "LOG=%OUT%\deck_priorda_log.txt"
set "STATUS=%T%\deck_priorda_status.txt"
set "PRIOR=sfm"
if /i "%~1"=="sift" ( set "PRIOR=sift" & shift )
if /i "%~1"=="deck" ( set "PRIOR=deck" & shift )
if /i "%~1"=="deckjoint" ( set "PRIOR=deckjoint" & shift )
set "ST="
:args
if not "%~1"=="" ( set "ST=!ST! %~1" & shift & goto args )
if "!ST!"=="" set "ST=Sol0052 Sol0474 Sol1965 Sol2022 Sol0477"
if not exist "%OUT%" mkdir "%OUT%"
if not exist "%DD%" mkdir "%DD%"
title deck depth - Prior Depth Anything (%PRIOR%)
>> "%STATUS%" echo %DATE% %TIME% deck_priorda %PRIOR% started: !ST!
echo ==== %date% %time% deck_priorda_v1p13 %PRIOR% !ST! >> "%LOG%"

rem 1. the code: the newest v1p13 bundle, in its own checkout
set "NB="
for /f "delims=" %%b in ('dir /b /a-d /o-d "%T%\rpp_v1p13_*.bundle" 2^>nul') do if not defined NB set "NB=%%b"
if not exist "%CODE%\.git" git clone -q D:\code\RPP "%CODE%"
git -C "%CODE%" fetch -q "%T%\%NB%" +v1p13:refs/remotes/bundle/v1p13 || ( >> "%STATUS%" echo %DATE% %TIME% deck_priorda FAILED: fetch %NB% & exit /b 2 )
git -C "%CODE%" checkout -q -f -B v1p13 refs/remotes/bundle/v1p13
rem 9 Dec 12:12: a newer added_hardware.py in _transfer\priorda_test (not in a bundle: a bundle would send both RPV
rem runners through every station again) is laid over the checkout
if exist "%T%\priorda_test\added_hardware.py" copy /y "%T%\priorda_test\added_hardware.py" "%CODE%\scripts\dev\rover_model_study\added_hardware.py" >nul
findstr /c:"priorda" "%CODE%\scripts\dev\rover_model_study\added_hardware.py" >nul || ( >> "%STATUS%" echo %DATE% %TIME% deck_priorda FAILED: %NB% has no priorda & exit /b 2 )
for %%F in (rpp_python.txt rpp_pds.txt rpp_scapes.txt rpp_cmods.txt) do if exist "D:\code\RPP\scripts\windows\%%F" copy /y "D:\code\RPP\scripts\windows\%%F" "%CODE%\scripts\windows\%%F" >nul
call "%CODE%\scripts\windows\rpp_env.bat"
echo code: %NB% >> "%LOG%"

rem 2. Prior Depth Anything in the deck-depth environment
set "PY=%DD%\venv\Scripts\python.exe"
if not exist "%PY%" python -m venv --system-site-packages "%DD%\venv" >> "%LOG%" 2>&1
if not exist "%PY%" ( >> "%STATUS%" echo %DATE% %TIME% deck_priorda FAILED: no venv & exit /b 2 )
"%PY%" -c "import torch, numpy; print('torch==' + torch.__version__.split('+')[0]); print('numpy==' + numpy.__version__)" > "%DD%\constraints.txt" 2>> "%LOG%"
if not exist "%DD%\Prior-Depth-Anything\.git" git clone -q https://github.com/SpatialVision/Prior-Depth-Anything.git "%DD%\Prior-Depth-Anything" >> "%LOG%" 2>&1
"%PY%" -c "import prior_depth_anything" 2>nul || (
  "%PY%" -m pip install -q einops huggingface_hub safetensors matplotlib -c "%DD%\constraints.txt" >> "%LOG%" 2>&1
  "%PY%" -m pip install -q --no-deps -e "%DD%\Prior-Depth-Anything" >> "%LOG%" 2>&1
)
"%PY%" -c "import torch_cluster" 2>nul && goto have_cluster
"%PY%" -c "import torch; v=torch.__version__.split('+'); c=v[1] if len(v)>1 else 'cpu'; print('https://data.pyg.org/whl/torch-'+'.'.join(v[0].split('.')[:2])+'.0+'+c+'.html')" > "%DD%\pyg_url.txt" 2>> "%LOG%"
set /p PYG=<"%DD%\pyg_url.txt"
echo torch_cluster from %PYG% >> "%LOG%"
"%PY%" -m pip install -q torch_cluster -f %PYG% -c "%DD%\constraints.txt" >> "%LOG%" 2>&1
:have_cluster
set "SHIM="
"%PY%" -c "import torch_cluster" 2>nul || (
  if not exist "%DD%\shim" mkdir "%DD%\shim"
  copy /y "%CODE%\scripts\dev\rover_model_study\torch_cluster_shim.py" "%DD%\shim\torch_cluster.py" >nul
  set "SHIM=%DD%\shim;"
  echo torch_cluster could not be installed - the stand-in in %DD%\shim is used >> "%LOG%"
)
"%PY%" -c "import torch; print('torch', torch.__version__, 'CUDA', torch.cuda.is_available())" >> "%LOG%" 2>&1
set "PYTHONPATH=%SHIM%%CODE%\src"
"%PY%" -c "import prior_depth_anything; print('Prior Depth Anything package ok')" >> "%LOG%" 2>&1 || ( >> "%STATUS%" echo %DATE% %TIME% deck_priorda: the package did not import - see %LOG% )

rem 3. the run
pushd "%OUT%"
"%PY%" "%CODE%\scripts\dev\rover_model_study\added_hardware.py" D:\rover_blocks_f3\single_sites --stations !ST! ^
  --depth priorda --pda-prior %PRIOR% --pda-device auto --out "%OUT%\added_priorda_%PRIOR%.npz" --hold-out Sol0477 ^
  --min-stations 3 --save-depth "%OUT%\pics_%PRIOR%" --save-pairs 3 >> "%LOG%" 2>&1
set "RC=%ERRORLEVEL%"
popd
set "LAST="
for /f "delims=" %%L in ('findstr /c:"depth: Prior Depth Anything on" "%LOG%"') do set "LAST=%%L"
echo ==== %date% %time% exit %RC% >> "%LOG%"
>> "%STATUS%" echo %DATE% %TIME% deck_priorda %PRIOR% exit %RC%: !LAST!
echo deck_priorda_v1p13: exit %RC% - !LAST!
endlocal
