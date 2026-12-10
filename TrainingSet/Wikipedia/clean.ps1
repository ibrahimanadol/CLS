$ErrorActionPreference = "Stop"
$outputRoot = Split-Path -Parent $PSScriptRoot
$outputRoot = Join-Path $outputRoot "Core/Wikipedia"

$files = @(Get-ChildItem -LiteralPath $outputRoot -Recurse -File -Filter "*.txt")
foreach ($file in $files) {
    $text = [System.IO.File]::ReadAllText($file.FullName)
    # Remove leftover edit/template artifacts from the Wikipedia HTML.
    $text = $text -replace '(?im)^\s*\(Learn how and when to remove this message\s*\)\s*$', ''
    $text = [regex]::Replace($text, '(?im)^\s*\(.*?\)\s*$', '')
    # Remove any remaining HTML tags.
    $text = [regex]::Replace($text, '<[^>]+>', ' ')
    $lines = @($text -split "`r?`n")
    $cleanLines = @()
    foreach ($line in $lines) {
        $trimmed = $line.Trim()
        if ([string]::IsNullOrWhiteSpace($trimmed)) {
            if ($cleanLines.Count -gt 0 -and $cleanLines[-1] -ne '') { $cleanLines += '' }
            continue
        }
        if ($trimmed -match '^@@') { continue }
        $cleanLines += $trimmed
    }
    while ($cleanLines.Count -gt 1 -and $cleanLines[-1] -eq '') { $cleanLines = $cleanLines[0..($cleanLines.Count - 2)] }
    $content = ($cleanLines -join "`n").Trim() + "`n"
    [System.IO.File]::WriteAllText($file.FullName, $content, [System.Text.UTF8Encoding]::new($false))
}
Write-Host "Cleaned $($files.Count) Wikipedia article files in $outputRoot"
