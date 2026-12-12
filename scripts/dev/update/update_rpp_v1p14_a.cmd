@echo off
rem D:\rover_blocks\_transfer\update_rpp_v1p14_a.cmd (11 Dec 2026, RPP 1.1.4.dev0, bundle rpp_v1p14_20261211a).
rem Christian, 15:35: "how do I push the latest version to github?"  As update_rpp_v1p13_q.cmd, for branch v1p14:
rem   1  D:\code\RPP: main pulled from GitHub, the bundle's v1p14 merged into it (stops if files are changed there)
rem   2  the checks a push needs: flake8 F on src\rpp and scripts, every source parses
rem   3  git push origin main  (no tag: nothing goes to PyPI; GitHub builds the docs site and runs the tests)
rem   4  pip install -e D:\code\RPP (no dependencies): python -m rpp ... and rpi use the merged code
rem The running RPV runner and the training have their own checkouts (D:\code\RPP_rpv14, D:\code\RPP_mc): not touched.
setlocal EnableDelayedExpansion
set "T=D:\rover_blocks\_transfer"
set "B="
for /f "delims=" %%b in ('dir /b /a-d /o-d "%T%\rpp_v1p14_*.bundle" 2^>nul') do if not defined B set "B=%T%\%%b"
set "R=D:\code\RPP"
if not defined B ( echo no rpp_v1p14 bundle in %T% & pause & exit /b 2 )
echo bundle %B%
cd /d "%R%" || ( echo no %R% & pause & exit /b 2 )
for /f "delims=" %%s in ('git status --porcelain --untracked-files=no') do ( echo STOPPED: changed files in %R% - nothing done & git status --short --untracked-files=no & pause & exit /b 2 )
git fetch -q "%B%" +v1p14:refs/remotes/bundle/v1p14 || ( echo STOPPED: the bundle could not be read & pause & exit /b 2 )
git checkout -q main || ( echo STOPPED: checkout main & pause & exit /b 2 )
git pull --no-rebase --no-edit origin main || ( echo STOPPED: pull & pause & exit /b 2 )
git merge --no-edit refs/remotes/bundle/v1p14 || ( echo STOPPED: the merge has conflicts - run "git merge --abort" and send this to Claude & pause & exit /b 2 )
git branch -f v1p14 refs/remotes/bundle/v1p14 >nul 2>&1
call "%R%\scripts\windows\rpp_env.bat"
python -c "import flake8" 2>nul && ( python -m flake8 --select F src/rpp scripts || ( echo STOPPED before the push: flake8 & pause & exit /b 2 ) )
python -c "import ast,pathlib;[ast.parse(p.read_text(encoding='utf-8'),str(p),feature_version=(3,11)) for p in pathlib.Path('src').rglob('*.py')];print('sources parse')" || ( echo STOPPED before the push: a source does not parse & pause & exit /b 2 )
set "PYTHONPATH=%R%\src"
python -c "import rpp;from rpp.ibr import single_sites as S;print('rpp',rpp.__version__,'- station code key',S.code_hash())"
git push origin main || ( echo STOPPED: the push failed - main is merged locally, push again with "git push origin main" & pause & exit /b 2 )
echo.
python -m pip install --no-deps -e "%R%" || echo the install failed - main is pushed
python -c "import rpp, rpp.mask.geometry_maps; print('installed rpp', rpp.__version__)"
echo.
echo done - GitHub builds the docs and runs the tests on main (about 45 min)
pause
