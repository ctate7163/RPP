@echo off
rem D:\rover_blocks\_transfer\push_github_pypi_v1p13.cmd (9 Dec 2026; Christian 08:58: "give a command to push the latest
rem version to github and pypi").
rem   push_github_pypi_v1p13.cmd          the newest rpp_v1p13_*.bundle's branch v1p13 to GitHub (ctate7163/rpp); the
rem                                       tests and docs workflows run on it.  main is not touched.
rem   push_github_pypi_v1p13.cmd pypi     the same, then the tag v<version> (now 1.1.3.devN), whose release workflow
rem                                       publishes it to PyPI as a PRE-release: "pip install --pre rover-photogrammetry"
rem                                       gets it, a plain "pip install" keeps the last final version.
rem The final 1.1.3 is not tagged here: its release workflow refuses a final version whose default mask (rpp_mask_v6) is
rem not uploaded, and the gates (spelling test, six stations reviewed) come first; the history rewrite is at that tag.
rem Checks first that nothing of paper\paper2 is tracked.  Uses your own git sign-in for GitHub.
setlocal EnableDelayedExpansion
set "T=D:\rover_blocks\_transfer"
set "CODE=D:\code\RPP_push"
set "NB="
for /f "delims=" %%b in ('dir /b /a-d /o-d "%T%\rpp_v1p13_*.bundle" 2^>nul') do if not defined NB set "NB=%%b"
if not defined NB ( echo no rpp_v1p13_*.bundle in %T% & pause & exit /b 2 )
if not exist "%CODE%\.git" git clone -q D:\code\RPP "%CODE%"
git -C "%CODE%" remote set-url origin https://github.com/ctate7163/rpp
git -C "%CODE%" fetch -q "%T%\%NB%" +v1p13:refs/heads/v1p13 || ( echo fetch of %NB% failed & pause & exit /b 2 )
git -C "%CODE%" checkout -q -f v1p13
for /f %%h in ('git -C "%CODE%" rev-parse --short HEAD') do set "HEAD=%%h"
for /f "tokens=2 delims==" %%v in ('findstr /b "__version__" "%CODE%\src\rpp\__init__.py"') do set "VER=%%~v"
set "VER=!VER: =!"
set "VER=!VER:"=!"
echo %NB%: commit %HEAD%, version !VER!
set "P2="
for /f "delims=" %%f in ('git -C "%CODE%" ls-files paper/paper2') do set "P2=%%f"
if defined P2 ( echo STOP: paper\paper2 files are tracked ^(!P2!^) - nothing pushed & pause & exit /b 3 )
git -C "%CODE%" push origin v1p13 || ( echo the push failed - nothing tagged & pause & exit /b 1 )
echo pushed: https://github.com/ctate7163/rpp/tree/v1p13
if /i not "%~1"=="pypi" ( echo no tag ^(add "pypi" to publish !VER! to PyPI as a pre-release^) & pause & exit /b 0 )
echo !VER! | findstr /i "dev rc" >nul || ( echo STOP: !VER! is a final version - tag it after the release gates, not here & pause & exit /b 3 )
git -C "%CODE%" tag -a v!VER! -m "RPP !VER! (pre-release)" || ( echo the tag v!VER! exists already & pause & exit /b 1 )
git -C "%CODE%" push origin v!VER! || ( echo the tag push failed & pause & exit /b 1 )
echo tagged v!VER!: the release workflow publishes it - https://github.com/ctate7163/rpp/actions
echo then: https://pypi.org/project/rover-photogrammetry/#history
pause
