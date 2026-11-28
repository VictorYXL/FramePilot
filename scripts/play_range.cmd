@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
call "%~dp0play_range_pico.cmd"
exit /b %errorlevel%
