[CmdletBinding()]
param(
    [ValidateSet("All", "Core", "Chat", "Expert")]
    [string]$Target = "All",

    [ValidatePattern('^[A-Za-z0-9._-]+$')]
    [string]$ModelName = "N0lanV4",

    [ValidateRange(1, 100)]
    [int]$CoreEpochs = 8,

    [ValidateRange(1, 100)]
    [int]$ChatEpochs = 15,

    [ValidateRange(1, 100)]
    [int]$ExpertEpochs = 8,

    [ValidateRange(1, 128)]
    [int]$ExpertRank = 8,

    [ValidateRange(260, 65536)]
    [int]$Vocab = 4096,

    [ValidateRange(8, 32768)]
    [int]$Context = 256,

    [ValidateRange(8, 8192)]
    [int]$Embedding = 128,

    [ValidateRange(1, 128)]
    [int]$Heads = 4,

    [ValidateRange(1, 256)]
    [int]$Layers = 4,

    [ValidateRange(8, 32768)]
    [int]$FeedForward = 384,

    [ValidateRange(1, 256)]
    [int]$Threads = 1,

    [ValidateRange(0, 32768)]
    [int]$Stride = 0,

    [ValidateRange(0.0, 0.5)]
    [double]$EvalSplit = 0.05,

    [string]$MemoryLimit,

    [string]$ExpertName,
    [string]$ResumeModel,
    [string]$OutputModel,
    [switch]$UpdateExpert,
    [switch]$ValidateOnly,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
if ($Embedding % $Heads -ne 0 -or (($Embedding / $Heads) % 2) -ne 0) {
    throw "Embedding must be divisible by Heads, and each attention head dimension must be even."
}
if ($FeedForward -lt $Embedding) { throw "FeedForward must be at least Embedding." }
$trainingRoot = $PSScriptRoot
$repoRoot = Split-Path -Parent $trainingRoot
$allPath = Join-Path $trainingRoot "All"
$catalogPath = Join-Path $allPath "manifest.json"
$catalog = Get-Content -LiteralPath $catalogPath -Raw | ConvertFrom-Json
if ($catalog.schema_version -ne 1) { throw "Unsupported All catalog schema version." }
$corePath = Join-Path $trainingRoot $catalog.datasets.core.path
$chatPath = Join-Path $trainingRoot $catalog.datasets.chat.path
$cliPath = Join-Path $repoRoot "build/cls.exe"
$modelRoot = Join-Path $repoRoot "models"
$baseModel = Join-Path $modelRoot "$ModelName-base.cls"
$chatModel = Join-Path $modelRoot "$ModelName.cls"
$checkpointRoot = Join-Path $modelRoot "checkpoints/$ModelName"
$logRoot = Join-Path $modelRoot "logs/$ModelName"
$effectiveStride = if ($Stride -gt 0) { $Stride } else { [Math]::Max(1, [int]($Context / 2)) }
$strictUtf8 = [System.Text.UTF8Encoding]::new($false, $true)

function Read-StrictUtf8([string] $Path) {
    $text = $strictUtf8.GetString([System.IO.File]::ReadAllBytes($Path))
    return $text.TrimStart([char]0xFEFF)
}

foreach ($requiredPath in @($corePath, $chatPath, $allPath, $catalogPath, $cliPath)) {
    if (-not (Test-Path -LiteralPath $requiredPath)) {
        throw "Required path not found: $requiredPath. Build the CLI before training."
    }
}

$coreFiles = @(Get-ChildItem -LiteralPath $corePath -Recurse -File -Filter "*.txt" | Sort-Object FullName)
$chatFiles = @(Get-ChildItem -LiteralPath $chatPath -Recurse -File -Filter "*.txt" | Sort-Object FullName)
$wikiRoot = Join-Path $corePath "Wikipedia"
$wikiFiles = @(Get-ChildItem -LiteralPath $wikiRoot -Recurse -File -Filter "*.txt" |
    Sort-Object FullName)
if ($coreFiles.Count -lt 2) { throw "Core needs at least two text files for a file-level evaluation split." }
if ($chatFiles.Count -eq 0) { throw "Chat contains no .txt files." }
$sourcesManifest = Join-Path $trainingRoot "Wikipedia/SOURCES.md"
if (-not (Test-Path -LiteralPath $sourcesManifest)) {
    throw "Wikipedia source attribution manifest is missing."
}
$sourceRows = @(Get-Content -LiteralPath $sourcesManifest |
    Where-Object { $_ -match '^\| [^|]+ \| [^|]+ \| \[' })
if ($wikiFiles.Count -eq 0 -or $wikiFiles.Count -ne $sourceRows.Count) {
    throw "Wikipedia article files ($($wikiFiles.Count)) do not match the source manifest ($($sourceRows.Count))."
}

$expertNames = @($catalog.experts.PSObject.Properties.Name | Sort-Object)
if (-not $expertNames.Count) { throw "All catalog defines no expert domains." }
foreach ($expertProperty in $catalog.experts.PSObject.Properties) {
    if ($expertProperty.Name -notmatch '^[a-z0-9_]+$') {
        throw "Invalid expert id in All catalog: $($expertProperty.Name)"
    }
    if (-not $expertProperty.Value.sources -or $expertProperty.Value.sources.Count -eq 0) {
        throw "Expert '$($expertProperty.Name)' has no source directories."
    }
    foreach ($source in $expertProperty.Value.sources) {
        $sourcePath = Join-Path $trainingRoot $source
        if (-not (Test-Path -LiteralPath $sourcePath -PathType Container)) {
            throw "Missing source for expert '$($expertProperty.Name)': $source"
        }
        if (-not (Get-ChildItem -LiteralPath $sourcePath -Recurse -File -Filter "*.txt" | Select-Object -First 1)) {
            throw "Expert source contains no .txt files: $source"
        }
    }
}

if ($Target -eq "Expert") {
    if ([string]::IsNullOrWhiteSpace($ExpertName)) { throw "-Target Expert requires -ExpertName <domain>." }
    if ($ExpertName -notin $expertNames) {
        throw "Unknown expert '$ExpertName'. Available domains: $($expertNames -join ', ')"
    }
    if ($UpdateExpert -and -not $ResumeModel) {
        throw "-UpdateExpert requires -ResumeModel containing that existing expert."
    }
}
elseif ($ExpertName -or $UpdateExpert) {
    throw "-ExpertName and -UpdateExpert are only valid with -Target Expert."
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
Write-Host ("All catalog: {0} expert domains. Sources are referenced, not copied into All." -f $expertNames.Count)
Write-Host ("Profile: vocab={0} context={1} embd={2} heads={3} layers={4} ffn={5} stride={6}." -f
    $Vocab, $Context, $Embedding, $Heads, $Layers, $FeedForward, $effectiveStride)
Write-Host "Training uses the CPU; pass -Threads N to parallelize large matrix operations."

if ($ValidateOnly) { return }

New-Item -ItemType Directory -Force -Path $logRoot | Out-Null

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

function Assert-OutputAvailable([string] $Path) {
    if (-not $Force -and (Test-Path -LiteralPath $Path)) {
        throw "Output already exists: $Path. Use -Force only if you intend to replace it."
    }
}

function Invoke-CoreTraining {
    Assert-OutputAvailable $baseModel
    $args = @(
        "train", $corePath, "--output", $baseModel, "--name", "$ModelName-base",
        "--vocab", "$Vocab", "--context", "$Context", "--embd", "$Embedding", "--heads", "$Heads",
        "--layers", "$Layers", "--ffn", "$FeedForward", "--epochs", "$CoreEpochs", "--batch", "8",
        "--lr", "0.0004", "--eval-split", "$EvalSplit", "--stride", "$effectiveStride", "--seed", "42",
        "--threads", "$Threads",
        "--checkpoint-dir", (Join-Path $checkpointRoot "core"), "--checkpoint-every", "1"
    )
    if (-not [string]::IsNullOrWhiteSpace($MemoryLimit)) {
        $args += @("--memory-limit", $MemoryLimit)
    }
    Invoke-LoggedCli $args (Join-Path $logRoot "core.log")
}

function Invoke-ChatTraining([string] $ResumePath) {
    Assert-OutputAvailable $chatModel
    $args = @(
        "train", $chatPath, "--resume", $ResumePath, "--output", $chatModel,
        "--name", "$ModelName", "--chat-format", "user-assistant", "--epochs", "$ChatEpochs",
        "--batch", "8", "--lr", "0.00005", "--eval-split", "$EvalSplit", "--seed", "42",
        "--threads", "$Threads",
        "--checkpoint-dir", (Join-Path $checkpointRoot "chat"), "--checkpoint-every", "1"
    )
    if (-not [string]::IsNullOrWhiteSpace($MemoryLimit)) {
        $args += @("--memory-limit", $MemoryLimit)
    }
    Invoke-LoggedCli $args (Join-Path $logRoot "chat.log")
}

if ($Target -eq "All" -or $Target -eq "Core") {
    Invoke-CoreTraining
}
if ($Target -eq "All" -or $Target -eq "Chat") {
    $chatResume = if ($ResumeModel) { $ResumeModel } else { $baseModel }
    if (-not (Test-Path -LiteralPath $chatResume)) {
        throw "Chat training needs a base model. Supply -ResumeModel or run -Target All first."
    }
    Invoke-ChatTraining $chatResume
}
if ($Target -eq "Expert") {
    $expert = $catalog.experts.$ExpertName
    $stagingRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("cls-expert-" + [guid]::NewGuid().ToString("N"))
    $expertOutput = if ($OutputModel) { $OutputModel } else { Join-Path $modelRoot "experts/$ExpertName.cls" }
    $resumePath = if ($ResumeModel) { $ResumeModel } else { $chatModel }
    if (-not (Test-Path -LiteralPath $resumePath)) { throw "Expert training base model not found: $resumePath" }
    Assert-OutputAvailable $expertOutput
    try {
        New-Item -ItemType Directory -Force -Path $stagingRoot | Out-Null
        $index = 0
        foreach ($source in $expert.sources) {
            $index++
            $destination = Join-Path $stagingRoot ("source-{0:D3}" -f $index)
            New-Item -ItemType Directory -Force -Path $destination | Out-Null
            Copy-Item -LiteralPath (Join-Path $trainingRoot $source) -Destination $destination -Recurse
        }
        $args = @(
            "train", $stagingRoot, "--resume", $resumePath, "--output", $expertOutput,
            "--name", "$ModelName-$ExpertName", "--expert", $ExpertName, "--adapter", "lora",
            "--freeze-core", "--epochs", "$ExpertEpochs",
            "--batch", "8", "--lr", "0.0001", "--eval-split", "$EvalSplit", "--seed", "42",
            "--stride", "$effectiveStride",
            "--threads", "$Threads",
            "--checkpoint-dir", (Join-Path $checkpointRoot "experts/$ExpertName"),
            "--checkpoint-every", "1"
        )
        if (-not [string]::IsNullOrWhiteSpace($MemoryLimit)) {
            $args += @("--memory-limit", $MemoryLimit)
        }
        if ($UpdateExpert) {
            $args += "--update-expert"
        }
        else {
            $args += @("--rank", "$ExpertRank")
        }
        Invoke-LoggedCli $args (Join-Path $logRoot "expert-$ExpertName.log")
    }
    finally {
        if (Test-Path -LiteralPath $stagingRoot) {
            Remove-Item -LiteralPath $stagingRoot -Recurse -Force
        }
    }
}

$resultModel = if ($Target -eq "All") { $chatModel } elseif ($Target -eq "Core") { $baseModel } `
    elseif ($Target -eq "Chat") { $chatModel } else {
        if ($OutputModel) { $OutputModel } else { Join-Path $modelRoot "experts/$ExpertName.cls" }
    }
Invoke-LoggedCli @("inspect", $resultModel, "--full") (Join-Path $logRoot "inspect-$Target.log")
Write-Host ""
Write-Host "Training complete: $resultModel"
Write-Host "Logs: $logRoot"
Write-Host "Review eval_loss by epoch and run regression prompts before promoting a checkpoint."
