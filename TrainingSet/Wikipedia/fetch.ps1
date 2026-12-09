$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$outputRoot = Join-Path $root "Core/Wikipedia"
$manifestPath = Join-Path $PSScriptRoot "SOURCES.md"
$retrieved = (Get-Date).ToUniversalTime().ToString("yyyy-MM-dd")
$userAgent = "CLS-training-corpus/1.0 (https://github.com/ibrahimanadol/CLS; research corpus)"

$articles = @(
    @{ Topic = "Science"; Title = "Scientific method" },
    @{ Topic = "Science"; Title = "Physics" },
    @{ Topic = "Science"; Title = "Chemistry" },
    @{ Topic = "Science"; Title = "Biology" },
    @{ Topic = "Science"; Title = "Ecology" },
    @{ Topic = "Science"; Title = "Evolution" },
    @{ Topic = "Science"; Title = "Climate change" },
    @{ Topic = "Science"; Title = "Water cycle" },
    @{ Topic = "Science"; Title = "Earth" },
    @{ Topic = "Science"; Title = "Solar System" },
    @{ Topic = "Science"; Title = "Moon" },
    @{ Topic = "Science"; Title = "Star" },
    @{ Topic = "Science"; Title = "Energy" },
    @{ Topic = "Science"; Title = "Electricity" },
    @{ Topic = "Science"; Title = "Force" },
    @{ Topic = "Science"; Title = "Light" },
    @{ Topic = "Science"; Title = "Sound" },
    @{ Topic = "Mathematics"; Title = "Arithmetic" },
    @{ Topic = "Mathematics"; Title = "Fraction" },
    @{ Topic = "Mathematics"; Title = "Percentage" },
    @{ Topic = "Mathematics"; Title = "Algebra" },
    @{ Topic = "Mathematics"; Title = "Geometry" },
    @{ Topic = "Mathematics"; Title = "Measurement" },
    @{ Topic = "Mathematics"; Title = "Statistics" },
    @{ Topic = "Mathematics"; Title = "Probability" },
    @{ Topic = "Mathematics"; Title = "Mathematical proof" },
    @{ Topic = "Health"; Title = "Human body" },
    @{ Topic = "Health"; Title = "Digestive system" },
    @{ Topic = "Health"; Title = "Respiratory system" },
    @{ Topic = "Health"; Title = "Nutrition" },
    @{ Topic = "Health"; Title = "Sleep" },
    @{ Topic = "Health"; Title = "Physical exercise" },
    @{ Topic = "Health"; Title = "Mental health" },
    @{ Topic = "Health"; Title = "Public health" },
    @{ Topic = "Health"; Title = "First aid" },
    @{ Topic = "Health"; Title = "Food safety" },
    @{ Topic = "Technology"; Title = "Computer" },
    @{ Topic = "Technology"; Title = "Internet" },
    @{ Topic = "Technology"; Title = "World Wide Web" },
    @{ Topic = "Technology"; Title = "Computer programming" },
    @{ Topic = "Technology"; Title = "Artificial intelligence" },
    @{ Topic = "Technology"; Title = "Machine learning" },
    @{ Topic = "Technology"; Title = "Renewable energy" },
    @{ Topic = "Technology"; Title = "Solar power" },
    @{ Topic = "Technology"; Title = "Wind power" },
    @{ Topic = "Technology"; Title = "Engineering" },
    @{ Topic = "Geography"; Title = "Geography" },
    @{ Topic = "Geography"; Title = "Continent" },
    @{ Topic = "Geography"; Title = "Ocean" },
    @{ Topic = "Geography"; Title = "Weather" },
    @{ Topic = "Geography"; Title = "Climate" },
    @{ Topic = "Geography"; Title = "Map" },
    @{ Topic = "Geography"; Title = "Ecosystem" },
    @{ Topic = "History"; Title = "History" },
    @{ Topic = "History"; Title = "Agriculture" },
    @{ Topic = "History"; Title = "Industrial Revolution" },
    @{ Topic = "History"; Title = "Ancient Egypt" },
    @{ Topic = "History"; Title = "Ancient Greece" },
    @{ Topic = "History"; Title = "Roman Empire" },
    @{ Topic = "History"; Title = "Middle Ages" },
    @{ Topic = "History"; Title = "Renaissance" },
    @{ Topic = "Society"; Title = "Culture" },
    @{ Topic = "Society"; Title = "Language" },
    @{ Topic = "Society"; Title = "Communication" },
    @{ Topic = "Society"; Title = "Democracy" },
    @{ Topic = "Society"; Title = "Government" },
    @{ Topic = "Society"; Title = "Human rights" },
    @{ Topic = "Society"; Title = "Economics" },
    @{ Topic = "Society"; Title = "Money" },
    @{ Topic = "Society"; Title = "United Nations" },
    @{ Topic = "English"; Title = "English language" },
    @{ Topic = "English"; Title = "Grammar" },
    @{ Topic = "English"; Title = "Reading" },
    @{ Topic = "English"; Title = "Writing" }
)

function ConvertTo-Slug([string] $Title) {
    $slug = $Title.ToLowerInvariant() -replace "[^a-z0-9]+", "_"
    return $slug.Trim("_")
}

$manifest = [System.Collections.Generic.List[string]]::new()
$manifest.Add("# Wikipedia article sources")
$manifest.Add("")
$manifest.Add("Retrieved: $retrieved (UTC)")
$manifest.Add("")
$manifest.Add('English Wikipedia article extracts fetched through the MediaWiki Action API (`action=parse`). HTML presentation markup, tables, and citation superscripts are removed; prose and section headings are retained as plain UTF-8. Long articles are shortened at a paragraph boundary. See [README.md](README.md) for license and attribution details.')
$manifest.Add("")
$manifest.Add("| Topic | Article | Article URL | Revision history |")
$manifest.Add("| --- | --- | --- | --- |")

foreach ($article in $articles) {
    $title = [string]$article.Title
    $encodedTitle = [uri]::EscapeDataString($title)
    $resolveUri = "https://en.wikipedia.org/w/api.php?action=query&format=json&prop=info&redirects=1&titles=$encodedTitle"
    $resolved = Invoke-RestMethod -Uri $resolveUri -Headers @{ "User-Agent" = $userAgent }
    $resolvedPage = $resolved.query.pages.PSObject.Properties.Value | Select-Object -First 1
    if (-not $resolvedPage -or $resolvedPage.missing) {
        throw "Wikipedia article '$title' does not exist."
    }
    $canonicalTitle = [string]$resolvedPage.title
    $canonicalEncodedTitle = [uri]::EscapeDataString($canonicalTitle)
    $uri = "https://en.wikipedia.org/w/api.php?action=parse&format=json&prop=text&page=$canonicalEncodedTitle"
    $response = Invoke-RestMethod -Uri $uri -Headers @{ "User-Agent" = $userAgent }
    $page = $response.parse
    if (-not $page -or [string]::IsNullOrWhiteSpace($page.text."*")) {
        throw "Wikipedia returned no article extract for '$title'."
    }

    $html = [string]$page.text."*"
    $html = [regex]::Replace($html, '(?is)<(script|style|table|figure|sup|nav|aside)\b[^>]*>.*?</\1>', ' ')
    $html = [regex]::Replace($html, '(?is)<span\b[^>]*class="[^"]*mw-editsection[^"]*"[^>]*>.*?</span>', ' ')
    $html = [regex]::Replace($html, '(?i)<h[1-6]\b[^>]*>', "`n@@CLS_HEADING@@")
    $html = [regex]::Replace($html, '(?i)</(p|h[1-6]|li|blockquote|tr)\s*>', "`n")
    $html = [regex]::Replace($html, '(?i)<br\b[^>]*>', "`n")
    $text = [regex]::Replace($html, '<[^>]+>', ' ')
    $text = [System.Net.WebUtility]::HtmlDecode($text)
    $text = $text -replace "`r`n?", "`n"
    $text = [regex]::Replace($text, '[ \t\u00A0]+', ' ')
    $text = [regex]::Replace($text, '\s+([,.;:!?])', '$1')
    $text = [regex]::Replace($text, '(?im)^\s*(References|External links|Further reading|See also|Notes|Bibliography)\s*$[\s\S]*$', '')
    $lines = [System.Collections.Generic.List[string]]::new()
    $inContents = $false
    foreach ($line in ($text -split "`n")) {
        $cleanLine = $line.Trim()
        if (-not $cleanLine) { continue }
        if ($cleanLine -eq "@@CLS_HEADING@@Contents") {
            $inContents = $true
            continue
        }
        if ($cleanLine -match '^(edit edit source|edit source)$') { continue }
        $cleanLine = $cleanLine -replace '^Main articles?:\s*', ''
        if ($cleanLine -match '^For other uses, see .*\.$') { continue }
        if ($cleanLine.StartsWith("@@CLS_HEADING@@")) {
            $inContents = $false
            $cleanLine = $cleanLine.Substring("@@CLS_HEADING@@".Length).Trim()
            if ($cleanLine -match '^(References|External links|Further reading|See also|Notes|Bibliography)$') {
                break
            }
            if ($cleanLine) { $lines.Add($cleanLine) }
            continue
        }
        if (-not $inContents) { $lines.Add($cleanLine) }
    }
    $text = $lines -join "`n"
    if ($text.Length -gt 14000) {
        $cutAt = $text.LastIndexOf("`n", 14000)
        if ($cutAt -lt 8000) { $cutAt = 14000 }
        $text = $text.Substring(0, $cutAt).TrimEnd() + "`n[Article extract shortened for training.]"
    }
    $text = $text.Trim()
    $fileName = "$(ConvertTo-Slug $title).txt"
    $topicPath = Join-Path $outputRoot ([string]$article.Topic)
    New-Item -ItemType Directory -Force -Path $topicPath | Out-Null
    $filePath = Join-Path $topicPath $fileName
    $content = "$canonicalTitle`n`n$text`n"
    [System.IO.File]::WriteAllText($filePath, $content, [System.Text.UTF8Encoding]::new($false))

    $encodedPath = [uri]::EscapeDataString($canonicalTitle).Replace("%20", "_")
    $articleUrl = "https://en.wikipedia.org/wiki/$encodedPath"
    $historyUrl = "https://en.wikipedia.org/w/index.php?title=$canonicalEncodedTitle&action=history"
    $manifest.Add("| $($article.Topic) | $canonicalTitle | [$canonicalTitle]($articleUrl) | [History]($historyUrl) |")
    Write-Host "Fetched $canonicalTitle ($($text.Length) characters)"
    Start-Sleep -Milliseconds 300
}

[System.IO.File]::WriteAllLines($manifestPath, $manifest, [System.Text.UTF8Encoding]::new($false))
Write-Host "Wrote $($articles.Count) article extracts to $outputRoot"
