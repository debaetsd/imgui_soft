# Replays the recorded corpus (default build/corpus, from imgui_soft_corpus) against the D3D11 backend (GPU and WARP).
# Output goes to -Log; BMPs of frames with max diff > 3 go to -Dump. Extra arguments are passed on
# (e.g. -Extra '--limit','100'  or  -Extra '--bench','20'  for timings only, '--no-warp' for a quick check).
param([string]$Exe = "$PSScriptRoot/../build/release/bin/imgui_soft_demo.exe", [string]$Dir = "$PSScriptRoot/../build/corpus",
      [string]$Log = "$PSScriptRoot/../build/replay.log", [string]$Dump = "$PSScriptRoot/../build/replay_fail", [string[]]$Extra = @())
& $Exe --replay $Dir --dump $Dump @Extra 2>&1 | Tee-Object -FilePath $Log | Select-Object -Last 40
