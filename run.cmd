@echo off
rem Launch tucsen-stitcher. Extra arguments are passed through, e.g.  run.cmd --overlap 0.4
set PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe
if not exist "%PY%" set PY=python
cd /d "%~dp0"
"%PY%" -m tucsen_stitcher --out "D:\Jai Bellare\tucsen-scans" %*
