@echo off
rem D:\rover_blocks\_transfer\update_rpp_v1p13_m.cmd (10 Dec 2026, RPP 1.1.3.dev11, bundle m).
rem Christian 12:40: "Give command to update rpp, remove parallel code versions and push the merged code to GitHub
rem with updated docs around rpp cmod build".
rem   1  D:\code\RPP: main pulled from GitHub, bundle m's v1p13 merged into it (stops if files are changed there)
rem   2  the checks a push needs: flake8 F on src\rpp and scripts, every source parses
rem   3  git push origin main  (no tag: nothing goes to PyPI; the docs site is built again by GitHub)
rem   4  the spare checkouts D:\code\RPP_* moved into D:\code\_to_delete (tidy_checkouts.py: only clean checkouts
rem      whose commit is in main; RPP_zdeck, RPP_rpi, RPP_freeze and RPP_direct stay).  Nothing is deleted.
rem The bundle is _transfer\direct_test\rpp_v1p13_20261210m.bundle: no run takes it from there.
setlocal EnableDelayedExpansion
set "T=D:\rover_blocks\_transfer"
set "B=%T%\direct_test\rpp_v1p13_20261210m.bundle"
set "R=D:\code\RPP"
if not exist "%B%" ( echo no %B% & pause & exit /b 2 )
cd /d "%R%" || ( echo no %R% & pause & exit /b 2 )
for /f "delims=" %%s in ('git status --porcelain --untracked-files=no') do ( echo STOPPED: changed files in %R% - nothing done & git status --short --untracked-files=no & pause & exit /b 2 )
git fetch -q "%T%\rpp_v1p13_20261209i.bundle" +v1p13:refs/remotes/bundle/v1p13i 2>nul
git fetch -q "%B%" +v1p13:refs/remotes/bundle/v1p13 || ( echo STOPPED: the bundle could not be read & pause & exit /b 2 )
git checkout -q main || ( echo STOPPED: checkout main & pause & exit /b 2 )
git pull --no-rebase --no-edit origin main || ( echo STOPPED: pull & pause & exit /b 2 )
git merge --no-edit refs/remotes/bundle/v1p13 || ( echo STOPPED: the merge has conflicts - run "git merge --abort" and send this to Claude & pause & exit /b 2 )
git branch -f v1p13 refs/remotes/bundle/v1p13 >nul 2>&1
call "%R%\scripts\windows\rpp_env.bat"
python -c "import flake8" 2>nul && ( python -m flake8 --select F src/rpp scripts || ( echo STOPPED before the push: flake8 & pause & exit /b 2 ) )
python -c "import ast,pathlib;[ast.parse(p.read_text(encoding='utf-8'),str(p),feature_version=(3,11)) for p in pathlib.Path('src').rglob('*.py')];print('sources parse')" || ( echo STOPPED before the push: a source does not parse & pause & exit /b 2 )
set "PYTHONPATH=%R%\src"
python -c "import sys,rpp,rpp.cmod_build;print('rpp',rpp.__version__,'- OpenCV loaded by cmod build:', 'cv2' in sys.modules)"
git push origin main || ( echo STOPPED: the push failed - main is merged locally, push again with "git push origin main" & pause & exit /b 2 )
echo.
echo pushed. The spare checkouts:
python "%T%\tidy_checkouts.py" --move
echo.
echo done - GitHub builds the docs and runs the tests on main (about 45 min)
pause
