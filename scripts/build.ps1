# Builds imgui_soft (Release) from any PowerShell: enters the VS x64 dev environment, then CMake.
# Output: build/release/bin/imgui_soft_demo.exe.
# -Corpus also builds imgui_soft_corpus (Dear ImGui Test Engine corpus generator, needs the third_party/imgui_test_engine submodule).
param([switch]$Corpus)
$ErrorActionPreference = 'Stop'
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -property installationPath
if (-not $env:VSCMD_VER) {
    Import-Module "$vs\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
    Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
}
Push-Location "$PSScriptRoot/.."
try {
    if (-not (Test-Path build/release/build.ninja)) { cmake --preset release }
    cmake -S . -B build/release "-DIMGUI_SOFT_CORPUS=$(if ($Corpus) { 'ON' } else { 'OFF' })" | Out-Null
    cmake --build --preset release
} finally { Pop-Location }
