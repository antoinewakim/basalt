# ada-gpu-check.ps1 - refuse a heavy step while the machine is not free, and say exactly what it looked at.
#
# Why this exists: on this box (63 GiB RAM, one 4090, a serving engine pinning tens of GiB) running Basalt's GPU test
# suite alongside a live engine pushed the Windows commit limit over and killed the engine that was answering. Test
# binaries allocate device buffers and page-locked host arenas, and the suite runs dozens of them one after another;
# convert.py maps every GGUF shard and quantizes, which is tens of GiB of its own.
#
#   powershell -NoProfile -File tools/ada-gpu-check.ps1                check, run nothing
#   powershell -NoProfile -File tools/ada-gpu-check.ps1 -Report        say what the card and memory are, refuse nothing
#   powershell -NoProfile -File tools/ada-gpu-check.ps1 -Convert       the check for convert.py: memory, not VRAM
#   powershell -NoProfile -File tools/ada-gpu-check.ps1 -- ctest --test-dir build-ada -L gpu
#
# What went wrong on 2026-12-05 at 11:29, seconds after a 22 GiB engine was closed: nvidia-smi answered used=56,
# total=50 for a 24564 MiB card, and the guard printed "card: -6 MiB VRAM free of 50 MiB" and refused a conversion that
# needs no VRAM at all. The refusal was right in spirit and unreadable in detail. Now: every number shown is one that
# passed a credibility check; an answer the card cannot have is named as the driver mid-release instead of arithmetic;
# the engine processes are printed with pid, start time and footprint, so "did I really stop it" has an answer; and
# the conversion is judged by memory, which is all it touches.

param(
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Cmd,
    [switch]$Convert,
    [switch]$Report
)

$BusyProcesses = 'strata', 'strata-vision', 'llama-server', 'llama-swap', 'vllm', 'ollama', 'basalt', 'ninfer'
$MinFreeVramMiB = 20000
$MinFreeRamGiB = 40
$MinCommitHeadroomGiB = 30
$MinRealisticTotalMiB = 4096        # no card on this machine is smaller; anything below that is not the card talking

function Refuse([string]$why) { Write-Host "REFUSED: $why"; exit 77 }

# ---------------------------------------------------------------- the card, one query with every field it will be asked about
$rows = & nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits 2>&1
if ($LASTEXITCODE -ne 0) { Refuse "nvidia-smi did not answer (exit $LASTEXITCODE): $((@($rows) -join ' / '))" }

$gpus = @()
foreach ($line in @($rows)) {
    $f = $line -split ',\s*'
    if ($f.Count -lt 5) { Refuse "nvidia-smi answered a line I cannot read: [$line]" }
    $used = 0; $total = 0; $util = 0
    $ok = [int]::TryParse($f[2].Trim(), [ref]$used) -and
          [int]::TryParse($f[3].Trim(), [ref]$total) -and
          [int]::TryParse($f[4].Trim(), [ref]$util)
    if (-not $ok -or $total -lt $MinRealisticTotalMiB -or $used -gt $total) {
        Refuse ("nvidia-smi's answer cannot be the card's: [$line]. Used above total, or a total under " +
                "$MinRealisticTotalMiB MiB, is what it says while it is still releasing a just-closed engine's memory." +
                ' Wait ten seconds and run it again.')
    }
    $gpus += [pscustomobject]@{ Index = $f[0].Trim(); Name = $f[1].Trim(); Used = $used; Total = $total; Util = $util }
}
if ($gpus.Count -eq 0) { Refuse 'nvidia-smi answered no GPU at all; is the driver loaded?' }

$free = 0; $sum = 0
foreach ($g in $gpus) {
    Write-Host ("card {0}: {1} - {2} MiB used of {3}, {4}% util" -f $g.Index, $g.Name, $g.Used, $g.Total, $g.Util)
    $free += $g.Total - $g.Used; $sum += $g.Total
}

# ---------------------------------------------------------------- what is holding memory right now
$busy = @(Get-Process -Name $BusyProcesses -ErrorAction SilentlyContinue | Where-Object { $_.Id -ne $PID })
foreach ($b in $busy) {
    $started = if ($b.StartTime) { $b.StartTime.ToString('HH:mm:ss') } else { '?' }
    Write-Host ("engine still running: {0} (pid {1}, started {2}, {3:N1} GiB in RAM)" -f
                $b.ProcessName, $b.Id, $started, ($b.WorkingSet64 / 1GB))
}

# ---------------------------------------------------------------- RAM and commit
$ram = Get-CimInstance Win32_OperatingSystem
$ramTotalGiB = [math]::Max($ram.TotalVisibleMemorySize, $ram.TotalPhysicalMemory) / 1MB
$freeGiB = $ram.FreePhysicalMemory / 1MB
$headroom = ($ram.TotalVirtualMemorySize - $ram.FreeVirtualMemory) / 1MB
try {
    $c = Get-Counter '\Memory\Available MBytes', '\Memory\Committed Bytes', '\Memory\Commit Limit' -ErrorAction Stop
    $v = @{}
    foreach ($e in $c.CounterSamples) { $v[[string]($e.Path.Split('\')[-1])] = $e.CookedValue }
    $freeGiB = $v['Available MBytes'] / 1024
    $headroom = ($v['Commit Limit'] - $v['Committed Bytes']) / 1GB
    Write-Host ("memory: {0:N1} GiB RAM free of {1:N1}; commit {2:N1} of {3:N1} GiB, {4:N1} free" -f
                $freeGiB, $ramTotalGiB, ($v['Committed Bytes'] / 1GB), ($v['Commit Limit'] / 1GB), $headroom)
} catch {
    Write-Host ("memory: {0:N1} GiB RAM free of {1:N1}; commit headroom {2:N1} GiB (from CIM, counters unavailable)" -f
                $freeGiB, $ramTotalGiB, $headroom)
}

if ($Report) { Write-Host 'report only: nothing refused.'; exit 0 }
if ($busy) {
    Refuse(('these are still running: ' +
            (($busy | ForEach-Object { "$($_.ProcessName) ($($_.Id))" }) -join ', ') +
            ' - stop them, then give the driver a few seconds to hand the card back'))
}
if ($headroom -lt $MinCommitHeadroomGiB) {
    Refuse("only $headroom GiB of commit headroom free (needs $MinCommitHeadroomGiB) - this step pages, stalls, or takes the engine down with it")
}
if ($freeGiB -lt $MinFreeRamGiB) { Refuse("only $freeGiB GiB of RAM is free (needs $MinFreeRamGiB)") }
if (-not $Convert -and $free -lt $MinFreeVramMiB) { Refuse("only $free MiB of VRAM is free (needs $MinFreeVramMiB)") }

if ($Convert) { Write-Host 'clear for a CPU and disk step.' } else { Write-Host 'clear.' }
if ($Cmd -and $Cmd.Count) {
    & $Cmd[0] $Cmd[1..($Cmd.Count - 1)]
    exit $LASTEXITCODE
}
exit 0
