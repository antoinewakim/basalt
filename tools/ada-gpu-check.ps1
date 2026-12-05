# ada-gpu-check.ps1 - refuse GPU work while something else owns the card.
#
# Why this exists: on this box (63 GiB RAM, one 4090, a serving engine pinning tens of GiB) running Basalt's GPU test
# suite alongside a live engine pushed the Windows commit limit over and killed the engine that was answering. Test
# binaries allocate device buffers and page-locked host arenas, and the suite runs dozens of them one after another.
#
# Run a GPU step through it:
#   powershell -NoProfile -File tools/ada-gpu-check.ps1 -- ctest --test-dir build-ada -L gpu
#   powershell -NoProfile -File tools/ada-gpu-check.ps1 -- bin\basalt.exe serve --config basalt_config.json
# It refuses unless the card is idle and the memory is there, and says what it looked at.

param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Cmd)

$BusyProcesses = 'strata', 'strata-vision', 'llama-server', 'llama-swap', 'vllm', 'ollama', 'basalt', 'ninfer'
$MinFreeVramMiB = 20000
$MinFreeRamGiB = 40
$MinCommitHeadroomGiB = 30

function Get-NvidiaSmi($query) {
    $out = & nvidia-smi --query-gpu=$query --format=csv,noheader,nounits 2>$null
    if ($LASTEXITCODE -ne 0) { return $null }
    return ($out | ForEach-Object { $_ -split ',\s*' })
}

function Fail([string]$why) { Write-Host "REFUSED: $why"; exit 77 }

$used = Get-NvidiaSmi 'memory.used'
$total = Get-NvidiaSmi 'memory.total'
if ($null -eq $used) { Fail 'nvidia-smi did not answer; is the driver loaded?' }

$busy = Get-Process -Name $BusyProcesses -ErrorAction SilentlyContinue |
        Where-Object { $_.Id -ne $PID } |
        ForEach-Object { "$($_.ProcessName) ($($_.Id))" }
if ($busy) { Fail "these are still running: $($busy -join ', '). Stop them first - the test suite and a serving engine do not share one card." }

$free = 0
$totalSum = 0
for ($i = 0; $i -lt $used.Count; $i++) { $free += ([int]$total[$i] - [int]$used[$i]); $totalSum += [int]$total[$i] }
Write-Host ("card: {0} MiB VRAM free of {1} MiB" -f $free, $totalSum)
if ($free -lt $MinFreeVramMiB) { Fail "only $free MiB of VRAM is free (needs $MinFreeVramMiB)" }

$os = Get-CimInstance Win32_OperatingSystem
$freeGiB = [math]::Round($os.FreePhysicalMemory / 1MB, 1)
$commitGiB = [math]::Round(($os.TotalVirtualMemorySize - $os.FreeVirtualMemory) / 1MB, 1)
$limitGiB = [math]::Round($os.TotalVirtualMemorySize / 1MB, 1)
$headroom = [math]::Round($limitGiB - $commitGiB, 1)
Write-Host ("memory: {0:N1} GiB RAM free of {1:N1}; commit {2:N1} of {3:N1} GiB" -f $freeGiB, [math]::Round($os.TotalVisibleMemorySize / 1MB, 1), $commitGiB, $limitGiB)
if ($freeGiB -lt $MinFreeRamGiB) { Fail "only $freeGiB GiB of RAM is free (needs $MinFreeRamGiB)" }
if ($headroom -lt $MinCommitHeadroomGiB) { Fail "only $headroom GiB of commit headroom left (needs $MinCommitHeadroomGiB) - a test run will page or fail" }

Write-Host 'clear.'
if ($Cmd -and $Cmd.Count) {
    & $Cmd[0] $Cmd[1..($Cmd.Count - 1)]
    exit $LASTEXITCODE
}
exit 0
