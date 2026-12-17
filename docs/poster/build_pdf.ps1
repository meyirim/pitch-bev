# Print poster.html to build/poster.pdf (A3) with headless Microsoft Edge.
# Run make_figures.py first. Usage: powershell -File docs/poster/build_pdf.ps1
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$edge = @("${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe",
          "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $edge) { throw "Microsoft Edge not found; open poster.html in Chrome and print to PDF (A3, no margins)." }
$profile = Join-Path $env:TEMP "pitchbev-poster-edge"
$pdf = Join-Path $here "build\poster.pdf"
$url = "file:///" + ((Join-Path $here "poster.html") -replace '\\', '/')
$p = Start-Process -FilePath $edge -PassThru -Wait -WindowStyle Hidden -ArgumentList @(
    "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--user-data-dir=$profile",
    "--print-to-pdf=$pdf", $url)
if ($p.ExitCode -ne 0) { throw "Edge exited with $($p.ExitCode)" }
Write-Output "wrote $pdf"
