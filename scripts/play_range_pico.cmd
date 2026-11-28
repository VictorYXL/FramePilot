@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
echo Script2Play via PICO COM4: 5-second start delay, then 30 seconds of control. Focus loss does not stop it.
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $admin=New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent()); if(-not $admin.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)){throw 'Run this script from an administrator terminal.'}; $g=@(Get-Process -Name 'VALORANT-Win64-Shipping' | Where-Object { $_.MainWindowHandle -ne 0 }); if($g.Count -ne 1){throw 'Expected one visible game window.'}; $models=(Invoke-RestMethod 'http://127.0.0.1:8000/v1/models' -TimeoutSec 5).data.id; if($models -notcontains 'script2play'){throw 'Local Script2Play model is not ready. Start scripts\serve_script2play.cmd first.'}; Write-Host 'Starting Script2Play; focus VALORANT during the 5-second countdown.'; & '.\.venv\Scripts\python.exe' 'src\script2play_live.py' --window $g[0].MainWindowTitle --port COM4 --start-delay 5 --duration 30; exit $LASTEXITCODE"
exit /b %errorlevel%
