# =============================================================================
# run_local_windows.ps1 — runs the Gradio prototype on a Windows laptop (RTX 4 GB)
#
# Purpose: defense demo — Qwen2.5-VL-3B 4-bit + SH adapter on the GPU, OCR on the CPU
#          (same prompt / generation parameters / min-max pixels / OCR engine as in eval).
#
# Quick usage (from the repository root):
#   .\demo              → offline, parallel OCR+model startup, opens the browser automatically
#   .\demo safe         → offline + -SequentialStart (~20 s slower, less RAM contention)
#   .\demo share        → creates a *.gradio.live link
#   .\demo nhom         -> offline, Final Model only, no selector = -NoCompare
#
# Commands (from any folder):
#   powershell -ExecutionPolicy Bypass -File src\prototype\run_local_windows.ps1
#   powershell -ExecutionPolicy Bypass -File src\prototype\run_local_windows.ps1 -Share
#   powershell -ExecutionPolicy Bypass -File src\prototype\run_local_windows.ps1 -Offline
#   powershell -ExecutionPolicy Bypass -File src\prototype\run_local_windows.ps1 -Mock
#   powershell -ExecutionPolicy Bypass -File src\prototype\run_local_windows.ps1 -OcrThreads 12
#   powershell -ExecutionPolicy Bypass -File src\prototype\run_local_windows.ps1 -NoBrowser
#   powershell -ExecutionPolicy Bypass -File src\prototype\run_local_windows.ps1 -Dark
#   powershell -ExecutionPolicy Bypass -File src\prototype\run_local_windows.ps1 -SequentialStart
#   powershell -ExecutionPolicy Bypass -File src\prototype\run_local_windows.ps1 -Offline -Examples
#   powershell -ExecutionPolicy Bypass -File src\prototype\run_local_windows.ps1 -Offline -NoCompare
#     -NoCompare passes --no_model_selector (Final Model only)
#
# Startup: the OCR worker starts in parallel with loading Qwen (default). -SequentialStart = .\demo safe.
# The Examples table is off by default; turn it back on with: -Offline -Examples.
# On defense day use -Offline (or .\demo) and open http://127.0.0.1:7860/?__theme=light
# =============================================================================

[CmdletBinding()]
param(
    [switch]$Share,
    [switch]$Offline,
    [switch]$Mock,
    [switch]$NoBrowser,
    [switch]$Dark,
    [switch]$SequentialStart,
    [switch]$Examples,
    [switch]$NoCompare,
    [int]$Port = 7860,
    [int]$OcrThreads = 12
)

$ErrorActionPreference = "Stop"

$Repo = "D:\FPT_university\termno9\ViVQA-VLM"
$EnvDir = "D:\envs\vivqa-demo"
$HfHome = "D:\hf_cache"
$Adapter = "D:\vivqa_models\SH\epoch_1"
$ExpectSha = "c9791e961aaa58fdcd7d9baafede3bd7bd8c902acc9cc43917306f1e0fecc354"
$ExamplesJson = "D:\vivqa_models\measure_2026-11-13\examples_local.json"

$Activate = Join-Path $EnvDir "Scripts\Activate.ps1"
if (-not (Test-Path $Activate)) {
    throw "venv not found: $EnvDir — recreate it as described in the README, Windows (RTX 4 GB) section."
}
. $Activate

$env:HF_HOME = $HfHome
$env:HF_HUB_CACHE = Join-Path $HfHome "hub"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

# By default Paddle sets OMP_NUM_THREADS=1 on import if the variable is unset → slow CPU OCR.
# Set it before spawning app/ocr_worker (child processes inherit the environment). mkldnn stays off.
if ($OcrThreads -lt 1) { throw "-OcrThreads must be >= 1" }
$env:OMP_NUM_THREADS = "$OcrThreads"
$env:MKL_NUM_THREADS = "$OcrThreads"
Write-Host "OCR CPU threads: OMP_NUM_THREADS=$OcrThreads MKL_NUM_THREADS=$OcrThreads"

if ($Offline) {
    $env:HF_HUB_OFFLINE = "1"
    $env:TRANSFORMERS_OFFLINE = "1"
    Write-Host "OFFLINE=1 (HF_HUB_OFFLINE + TRANSFORMERS_OFFLINE)"
} else {
    Remove-Item Env:HF_HUB_OFFLINE -ErrorAction SilentlyContinue
    Remove-Item Env:TRANSFORMERS_OFFLINE -ErrorAction SilentlyContinue
}

Set-Location $Repo

$pyArgs = @("-m", "src.prototype.app", "--port", "$Port")
if ($Mock) {
    $pyArgs += "--mock"
} else {
    $pyArgs += @("--adapter", $Adapter, "--expect_adapter_sha", $ExpectSha, "--ocr_device", "cpu")
}
if ($SequentialStart) {
    $pyArgs += "--sequential-start"
    Write-Host "STARTUP=sequential (OCR ready first, then Qwen is loaded)"
} else {
    Write-Host "STARTUP=parallel (OCR worker starts in parallel with loading Qwen)"
}
if ($Share) {
    $pyArgs += "--share"
}
# The Examples table is off by default; --examples_json is passed only with -Examples
if ($Examples -and (-not $Mock) -and (Test-Path $ExamplesJson)) {
    $pyArgs += @("--examples_json", $ExamplesJson)
    Write-Host "EXAMPLES=on ($ExamplesJson)"
} else {
    Write-Host "EXAMPLES=off (turn on with: -Examples)"
}
if ($NoCompare) {
    $pyArgs += "--no_model_selector"
}

Write-Host "python $($pyArgs -join ' ')"
Write-Host "Loading the model. The browser opens automatically when ready; or wait for the line 'Running on local URL' and open http://127.0.0.1:$Port (light theme; for the dark theme add -Dark). Stop: Ctrl+C."
$browserJob = $null
$exitCode = 1
if (-not $NoBrowser -and -not $Mock) {
    $pollUrl = "http://127.0.0.1:$Port"
    if ($Dark) {
        $openUrl = $pollUrl
    } else {
        $openUrl = "$pollUrl/?__theme=light"
    }
    $browserJob = Start-Job -ScriptBlock {
        param($poll, $open)
        $deadline = (Get-Date).AddSeconds(300)
        while ((Get-Date) -lt $deadline) {
            try {
                $r = Invoke-WebRequest -Uri $poll -UseBasicParsing -TimeoutSec 2
                if ($r.StatusCode -eq 200) {
                    Start-Process $open
                    Write-Output "Browser opened: $open"
                    return
                }
            } catch {}
            Start-Sleep -Seconds 3
        }
        Write-Output "Could not open the browser within 300 s ($open)"
    } -ArgumentList $pollUrl, $openUrl
}

try {
    & python @pyArgs
    $exitCode = $LASTEXITCODE
} finally {
    if ($null -ne $browserJob) {
        try {
            $out = Receive-Job -Job $browserJob -ErrorAction SilentlyContinue
            if ($out) { $out | ForEach-Object { Write-Host $_ } }
        } catch {}
        Stop-Job -Job $browserJob -ErrorAction SilentlyContinue
        Remove-Job -Job $browserJob -Force -ErrorAction SilentlyContinue
    }
}
exit $exitCode
