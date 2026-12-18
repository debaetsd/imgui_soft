# Runs --check (against the D3D11 backend, GPU and WARP) over every scene; images go to -Dir.
param([string]$Exe = "$PSScriptRoot/../build/release/bin/imgui_soft_demo.exe", [string]$Dir = "$PSScriptRoot/../build/check", [string[]]$Extra = @())
New-Item -ItemType Directory -Force $Dir | Out-Null
$runs = @(
    @('--scene', 'demo'), @('--scene', 'demo-light'), @('--scene', 'demo-noaa'), @('--scene', 'demo-x2'),
    @('--scene', 'text'), @('--scene', 'shapes'), @('--scene', 'overlap'), @('--scene', 'images'),
    @('--scene', 'demo', '--size', '1920x1080'), @('--scene', 'demo', '--size', '3840x2160')
)
foreach ($r in $runs) { & $Exe --check $Dir @r @Extra 2>&1 | Where-Object { $_ -notmatch '^images written' } }
