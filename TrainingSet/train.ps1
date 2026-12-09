[CmdletBinding()]
param(
    [ValidateRange(1, 100)]
    [int]$CoreEpochs = 8,

    [ValidateRange(1, 100)]
    [int]$ChatEpochs = 15,

    [switch]$ValidateOnly,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$trainingRoot = $PSScriptRoot
$repoRoot = Split-Path -Parent $trainingRoot
$corePath = Join-Path $trainingRoot "Core"
$chatPath = Join-Path $trainingRoot "Chat"
$allPath = Join-Path $trainingRoot "All"
$cliPath = Join-Path $repoRoot "build/cls.exe"
$modelRoot = Join-Path $repoRoot "models"
$baseModel = Join-Path $modelRoot "N0lanV4-base.cls"
$chatModel = Join-Path $modelRoot "N0lanV4.cls"
$checkpointRoot = Join-Path $modelRoot "checkpoints/N0lanV4"
$logRoot = Join-Path $modelRoot "logs/N0lanV4"
$strictUtf8 = [System.Text.UTF8Encoding]::new($false, $true)

function Read-StrictUtf8([string] $Path) {
    $text = $strictUtf8.GetString([System.IO.File]::ReadAllBytes($Path))
    return $text.TrimStart([char]0xFEFF)
}

foreach ($requiredPath in @($corePath, $chatPath, $allPath, $cliPath)) {
    if (-not (Test-Path -LiteralPath $requiredPath)) {
        throw "Required path not found: $requiredPath. Build the CLI before training."
    }
}

$coreFiles = @(Get-ChildItem -LiteralPath $corePath -Recurse -File -Filter "*.txt" | Sort-Object FullName)
$chatFiles = @(Get-ChildItem -LiteralPath $chatPath -Recurse -File -Filter "*.txt" | Sort-Object FullName)
$wikiFiles = @(Get-ChildItem -LiteralPath (Join-Path $corePath "Wikipedia") -Recurse -File -Filter "*.txt" |
    Sort-Object FullName)
if ($coreFiles.Count -lt 2) { throw "Core needs at least two text files for a file-level evaluation split." }
if ($chatFiles.Count -eq 0) { throw "Chat contains no .txt files." }
if ($wikiFiles.Count -ne 74) { throw "Expected 74 curated Wikipedia files; found $($wikiFiles.Count)." }
if (-not (Test-Path -LiteralPath (Join-Path $trainingRoot "Wikipedia/SOURCES.md"))) {
    throw "Wikipedia source attribution manifest is missing."
}

$coreBytes = [long]0
$coreWords = [long]0
foreach ($file in $coreFiles) {
    $text = Read-StrictUtf8 $file.FullName
    if ([string]::IsNullOrWhiteSpace($text)) { throw "Empty Core file: $($file.FullName)" }
    if ($text.Contains([char]0xFFFD)) { throw "Invalid UTF-8 replacement character in: $($file.FullName)" }
    $coreBytes += $file.Length
    $coreWords += [regex]::Matches($text, '\b[\p{L}\p{N}]+\b').Count
}

$chatExamples = [long]0
foreach ($file in $chatFiles) {
    $text = Read-StrictUtf8 $file.FullName
    if ([string]::IsNullOrWhiteSpace($text)) { throw "Empty Chat file: $($file.FullName)" }
    if ($text.Contains([char]0xFFFD)) { throw "Invalid UTF-8 replacement character in: $($file.FullName)" }
    $blocks = [regex]::Split($text.Trim(), '(?:\r?\n)[ \t]*(?:\r?\n)+')
    foreach ($block in $blocks) {
        if ([string]::IsNullOrWhiteSpace($block)) { continue }
        $lines = @($block -split '\r?\n')
        $userCount = [regex]::Matches($block, '(?m)^User: ').Count
        $assistantCount = [regex]::Matches($block, '(?m)^Assistant: ').Count
        if ($lines.Count -lt 2 -or
            -not $lines[0].StartsWith("User: ") -or
            -not $lines[1].StartsWith("Assistant: ") -or
            $userCount -ne 1 -or $assistantCount -ne 1) {
            throw "Invalid Chat example in $($file.FullName): expected one User:/Assistant: pair per paragraph."
        }
        $chatExamples++
    }
}

Write-Host "Dataset validation passed."
Write-Host ("Core: {0} files, {1:N0} bytes, about {2:N0} words; Wikipedia: {3} articles." -f
    $coreFiles.Count, $coreBytes, $coreWords, $wikiFiles.Count)
Write-Host ("Chat: {0} files, {1:N0} validated dialogue examples." -f $chatFiles.Count, $chatExamples)
Write-Host "All/Core/Chat directories are present. Only Core and Chat are used; All is intentionally not duplicated."
Write-Host "Profile: vocab=4096 context=256 embd=128 heads=4 layers=4 ffn=384 (~1.71M parameters)."
Write-Host "Training is CPU-only and single-threaded in this build. The D3D12 GPU path tests matmul, not model training."

if ($ValidateOnly) { return }

if (-not $Force -and ((Test-Path -LiteralPath $baseModel) -or (Test-Path -LiteralPath $chatModel))) {
    throw "N0lanV4 output already exists. Use -Force only if you intend to replace it."
}

New-Item -ItemType Directory -Force -Path $logRoot | Out-Null
$coreLog = Join-Path $logRoot "core.log"
$chatLog = Join-Path $logRoot "chat.log"
$coreCheckpointDir = Join-Path $checkpointRoot "core"
$chatCheckpointDir = Join-Path $checkpointRoot "chat"

function Invoke-LoggedCli([string[]] $Arguments, [string] $LogPath) {
    Write-Host ""
    Write-Host ("Running: cls " + ($Arguments -join " "))
    $savedErrorActionPreference = $ErrorActionPreference
    try {
        # PowerShell 5.1 turns native stderr lines into ErrorRecords. CLS uses
        # stderr for ordinary logs, so keep those records from aborting a run.
        $ErrorActionPreference = "Continue"
        & $cliPath @Arguments 2>&1 |
            ForEach-Object {
                if ($_ -is [System.Management.Automation.ErrorRecord]) {
                    $_.Exception.Message
                }
                else {
                    $_
                }
            } |
            Tee-Object -FilePath $LogPath
        $exitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $savedErrorActionPreference
    }
    if ($exitCode -ne 0) {
        throw "CLS exited with code $exitCode. See log: $LogPath"
    }
}

$coreArgs = @(
    "train", $corePath,
    "--output", $baseModel,
    "--name", "N0lanV4-base",
    "--vocab", "4096",
    "--context", "256",
    "--embd", "128",
    "--heads", "4",
    "--layers", "4",
    "--ffn", "384",
    "--epochs", "$CoreEpochs",
    "--batch", "8",
    "--lr", "0.0004",
    "--eval-split", "0.05",
    "--stride", "128",
    "--seed", "42",
    "--checkpoint-dir", $coreCheckpointDir,
    "--checkpoint-every", "1"
)
Invoke-LoggedCli $coreArgs $coreLog

$chatArgs = @(
    "train", $chatPath,
    "--resume", $baseModel,
    "--output", $chatModel,
    "--name", "N0lanV4",
    "--chat-format", "user-assistant",
    "--epochs", "$ChatEpochs",
    "--batch", "8",
    "--lr", "0.00005",
    "--eval-split", "0.05",
    "--seed", "42",
    "--checkpoint-dir", $chatCheckpointDir,
    "--checkpoint-every", "1"
)
Invoke-LoggedCli $chatArgs $chatLog

Invoke-LoggedCli @("inspect", $chatModel, "--full") (Join-Path $logRoot "inspect.log")
Write-Host ""
Write-Host "Training complete: $chatModel"
Write-Host "Logs: $logRoot"
Write-Host "Review eval_loss by epoch in the logs before treating the model as useful."
