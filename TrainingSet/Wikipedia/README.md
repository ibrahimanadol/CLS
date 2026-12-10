# Wikipedia source corpus

This directory contains the provenance and refresh tooling for a curated,
English-language selection of Wikipedia articles used as supplementary Core
training text. The frozen extracts are stored under `../Core/Wikipedia/`; they
are part of the training corpus, not a live Wikipedia feed.

## Attribution and license

The article text is retrieved from the English Wikipedia, a Wikimedia
Foundation project. Wikipedia text is available under the Creative Commons
Attribution-ShareAlike 4.0 International License
([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)), with some
legacy contributions also available under the
[GNU Free Documentation License](https://www.gnu.org/licenses/fdl-1.3.html).
These extracts and adaptations are redistributed under the applicable
share-alike terms. The CLS software license does not change the terms for this
corpus.

Each article file names its Wikipedia article. The reproducible source list,
article URLs, history links, retrieval date, and extraction method are recorded
in `SOURCES.md`. Article contributors are credited through each linked page
history. The extraction removes HTML, tables, and citation markers, and
shortens long pages; these modifications should be considered when reusing the
text. Wikipedia content can change; this checked-in snapshot is not
automatically refreshed.

## Refreshing

Run the PowerShell script from the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File TrainingSet/Wikipedia/fetch.ps1
```

The script uses the public MediaWiki API with a descriptive User-Agent and a
short delay between requests. Review changes and refresh the source manifest
when updating the snapshot. After fetching (or manually editing the extracts),
run the cleanup pass:

```powershell
powershell -ExecutionPolicy Bypass -File TrainingSet/Wikipedia/clean.ps1
```

It removes leftover edit/template artifacts and stray HTML tags from the article
files under `../Core/Wikipedia/`.
