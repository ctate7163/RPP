@echo off
REM ======================================================================================================
REM RPP - make_figures.bat (0.91, 20 Oct 2026; 1.1.0: the promoted calibrations): the standard figure set, like make_maps.bat
REM
REM Double-click it. Writes into "Claude outputs\figures_<yyyymmdd>" (200 dpi):
REM   navcam_rig_trends_<tag>.png                 rig pitch / yaw / roll against sol, stereo cx against temperature
REM   navcam_intrinsics_vs_temperature_<tag>.png  fx, fy, cx, cy of the joint against temperature, the block bins
REM   navcam_block_table_<tag>.md/.json, rig_drift_refit_<tag>.json
REM   lmst_histogram_<tag>.png + _by_site.csv     the blocks' LMST (Navcam, Mastcam-Z 34)
REM   station_maps_<tag>\<block>.png              the blocks' station maps
REM   zcam_rig_trends_<tag>.png                   Mastcam-Z rig rotations and baseline - CAHV against sol and lens T
REM   zcam_focus_lines_vs_temperature_<tag>.png   the Mastcam-Z blocks' focus lines against lens temperature
REM   deck_fiducials_label_vs_constrained_<tag>.png  0.97.0: the deck fiducials of the sol 1642 Navcam frame (_early_: sol 448, all nine)
REM                                                  (_sol0032_: sol 32 NRF; 1.1.5.dev31 _sol0031_: sol 31 NLF_0031_0669701705, full res)
REM   deck_fiducials_and_vfs_<tag>.png            0.98.10: the same with the vicarious fiducials (_early_: sol 448)
REM   navcam_baseline_deck_joint_<tag>.png        0.97.0: the deck joint's Navcam baseline against temperature and sol
REM   navcam_fiducial_coverage_<tag>.png          1.1.2: where the deck fiducials fall in the NL and NR frames (128-px cells)
REM   site_map_<tag>.png                          figure 2 of make_maps (crater | traverse, the official blocks)
REM   zcam<zoom>_efl_vs_focus_<joint>.png         0.95.2: efl vs focus of the newest 34, 48 and 63 mm joints
REM   hazcam_rig_trends_<F|R>_<fit>.png           0.95.2: the newest Hazcam fit: rig trends of each pair
REM   hazcam_efl_vs_temperature_<fit>.png         0.95.2: and the four eyes' focal length against temperature
REM   joss_figure1..4*.png (+ .json)              1.0: the JOSS paper's figures 1-4, 400 dpi (rpp_studies.paper.joss_figures):
REM                                              pipeline diagram (+ .svg); Navcam pairs sol 9 / 52; blocks Butler Landing,
REM                                              Van Zyl Overlook, Rockytop; stations sol 9 / 461 / 52 - each skipped with one
REM                                              line when its input is missing. Freeze-3 blocks: RPP_FREEZE_ROOT (default
REM                                              D:\rover_blocks_f3). RPP_FIG_ARGS=--joss none leaves them out.
REM Other joints or a Hazcam fit: set RPP_FIG_ARGS=--zcam-joints FOLDER ... --hazcam FOLDER (or - for none)
REM
REM   make_figures.bat [NAVCAM_JOINT_FOLDER] [ZCAM_CALIBRATION_FOLDER] [DPI]
REM Defaults: the Navcam joint and the 34 mm joint the models in use came from (else the newest navcal_tied_* and
REM zcam34_calibration_*); 200 dpi.  Blocks: RPP_FIG_ROOT, default the freeze root (D:\rover_blocks_f3).
REM Pass - to skip one (make_figures.bat - D:\scapes\camera_analysis\zcam34_calibration_20261021).
REM Set RPP_NOPAUSE=1 to run it from another script.
REM ======================================================================================================
setlocal EnableExtensions EnableDelayedExpansion
for %%I in ("%~dp0..\..") do set "RPP_HOME=%%~fI"
set "RPP_WIN=%RPP_HOME%\scripts\windows"
if exist "%RPP_WIN%\rpp_env.bat" ( call "%RPP_WIN%\rpp_env.bat" || ( pause & exit /b 1 ) )
if not defined RPP_SCAPES set "RPP_SCAPES=D:\rover_blocks"
set "CA=%RPP_SCAPES%\camera_analysis"
REM 1.1.5.dev30 (Christian, 18 Dec 2026: "Does this use the final pf3 values?"): the blocks the figures read are the
REM freeze's (RPP_FREEZE_ROOT, default D:\rover_blocks_f3), the ones pf3 fitted.  Since 16 Dec D:\rover_blocks holds the
REM f4 alignments ("1 finished blocks"), and the rig drift refit then failed (KeyError 'Q2').  RPP_FIG_ROOT picks another.
if not defined RPP_FIG_ROOT (
  if defined RPP_FREEZE_ROOT ( set "RPP_FIG_ROOT=%RPP_FREEZE_ROOT%" ) else ( set "RPP_FIG_ROOT=D:\rover_blocks_f3" )
)

REM 1.1.0 (Christian, 30 Nov 2026: "make_figures.bat should use the last valid calibration results, which are not from
REM f3 final"): the Navcam joint, the Mastcam-Z joints and the Hazcam fit the camera models in use were PROMOTED from
REM (their CHANGES.md: rpp_studies.paper.calib_sources), not the newest folders - the newest are tests or runs never
REM promoted (navcal_tied_fxfy_test_aniso; freeze 3's navcal_tied_20261124, degenerate).  The newest folder only
REM where the record names none.  An argument or RPP_FIG_ARGS still picks by hand.
set "STUDY=%~1"
if "%STUDY%"=="" for /f "usebackq delims=" %%D in (`python -m rpp_studies.paper.calib_sources --get navcam 2^>nul`) do set "STUDY=%%D"
if "%STUDY%"=="" for /f "delims=" %%D in ('dir /b /ad /o:d "%CA%\navcal_tied_*" 2^>nul') do set "STUDY=%CA%\%%D"
if not defined RPP_FIG_ARGS (
  set "ZJ="
  for /f "usebackq delims=" %%D in (`python -m rpp_studies.paper.calib_sources --get zcam-joints 2^>nul`) do set "ZJ=%%D"
  set "HZ="
  for /f "usebackq delims=" %%D in (`python -m rpp_studies.paper.calib_sources --get hazcam 2^>nul`) do set "HZ=%%D"
  if defined ZJ set "RPP_FIG_ARGS=--zcam-joints !ZJ!"
  if defined HZ set "RPP_FIG_ARGS=!RPP_FIG_ARGS! --hazcam "!HZ!""
)
set "ZCAM=%~2"
REM 1.1.5.dev30: the Mastcam-Z 34 mm rig trends from the promoted 34 mm joint (pf3 Z034_held), not the newest
REM zcam34_calibration_* (20 Oct, before freeze 3); that folder only where no promotion names one
if "%ZCAM%"=="" for /f "usebackq delims=" %%D in (`python -m rpp_studies.paper.calib_sources --get zcam34 2^>nul`) do set "ZCAM=%%D"
if "%ZCAM%"=="" for /f "delims=" %%D in ('dir /b /ad /o:d "%CA%\zcam34_calibration_*" 2^>nul') do set "ZCAM=%CA%\%%D"
set "DPI=%~3"
if "%DPI%"=="" set "DPI=200"

call "%RPP_WIN%\m20_dem_env.bat"
for /f %%d in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd"') do set "TODAY=%%d"
set "OUT=%RPP_HOME%\Claude outputs\figures_%TODAY%"
if not exist "%OUT%" mkdir "%OUT%"

set "ARGS=--root "%RPP_FIG_ROOT%" --out "%OUT%" --dpi %DPI%"
if not "%STUDY%"=="-" if not "%STUDY%"=="" (
  set "ARGS=!ARGS! --study "%STUDY%""
  for %%F in ("%STUDY%") do set "TAG=%%~nxF"
  REM 1.1.1: a pf3 loop's joint (<pf3>\N6) is tagged pf3_N6, as the Hazcam and Mastcam-Z figures are
  echo !TAG!| findstr /r /x "N[0-9][0-9]*" >nul && for %%P in ("%STUDY%\..") do set "TAG=%%~nxP_!TAG!"
)
if not "%ZCAM%"=="-" if not "%ZCAM%"=="" set "ARGS=!ARGS! --zcam "%ZCAM%""
if not defined TAG if not "%ZCAM%"=="-" if not "%ZCAM%"=="" for %%F in ("%ZCAM%") do set "TAG=%%~nxF"
if defined TAG set "ARGS=!ARGS! --tag !TAG!"

python -m rpp_studies.paper.calib_sources
echo make_figures: blocks       %RPP_FIG_ROOT%  (site group ecam_consensus_pf3)
echo make_figures: Navcam joint  %STUDY%
echo make_figures: other args    !RPP_FIG_ARGS!
echo make_figures: Mastcam-Z     %ZCAM%
echo make_figures: DTMs          %M20_DEMS%
echo make_figures: out           %OUT%  (%DPI% dpi)
python -m rpp_studies.paper.paper_figures !ARGS! %RPP_FIG_ARGS%
if errorlevel 1 ( echo make_figures: FAILED ^(see above^) & if not defined RPP_NOPAUSE pause & exit /b 1 )
echo make_figures: done - %OUT%
if not defined RPP_NOPAUSE pause
exit /b 0
