# Runs the benchmark over every scene (and the demo at 1080p and 4K) and prints one summary line
# each. Extra arguments go to every run (e.g. -Extra '--threads','8'); -Exe picks the binary.
# -Quick runs a subset (demo, demo-light, text, shapes, demo at 4K).
param([string]$Exe = "$PSScriptRoot/../build/release/bin/imgui_soft_demo.exe", [int]$Frames = 300, [string[]]$Extra = @(), [switch]$Quick)
$runs = @(
    @('--scene', 'demo'), @('--scene', 'demo-light'), @('--scene', 'demo-noaa'), @('--scene', 'demo-x2'),
    @('--scene', 'text'), @('--scene', 'shapes'), @('--scene', 'overlap'), @('--scene', 'images'),
    @('--scene', 'demo', '--size', '1920x1080'), @('--scene', 'demo', '--size', '3840x2160')
)
if ($Quick) { $runs = $runs[0, 1, 4, 5, 9] }
foreach ($r in $runs) {
    & $Exe --bench $Frames @r @Extra 2>&1 | Select-String '^summary' | ForEach-Object { $_.Line }
}
