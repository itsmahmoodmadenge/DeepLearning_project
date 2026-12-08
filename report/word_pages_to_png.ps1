param([string]$Docx, [string]$OutDir, [int]$MaxPages = 60)
# Renders each page of a Word document to an EMF file (no PDF filter needed).
New-Item -ItemType Directory -Force $OutDir | Out-Null
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($Docx, $false, $true)
    $win = $doc.ActiveWindow
    $win.View.Type = 3          # print layout
    $pages = $win.Panes(1).Pages
    $n = [Math]::Min($pages.Count, $MaxPages)
    for ($i = 1; $i -le $n; $i++) {
        $bits = $pages.Item($i).EnhMetaFileBits
        [IO.File]::WriteAllBytes((Join-Path $OutDir ("page_{0:D2}.emf" -f $i)), [byte[]]$bits)
    }
    "pages: $n"
    $doc.Close($false)
} finally {
    $word.Quit()
}
