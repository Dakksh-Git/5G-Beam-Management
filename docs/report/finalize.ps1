# Open the built report in Word, update every field (TOC, list of figures, list of tables, page numbers),
# save, and export a PDF next to it. Run: pwsh docs/report/finalize.ps1
$ErrorActionPreference = 'Stop'
$docx = Join-Path $PSScriptRoot 'Project_Report_5G_Beam_Management.docx'
$pdf = [IO.Path]::ChangeExtension($docx, '.pdf')
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
  $d = $word.Documents.Open($docx, $false, $false)
  for ($pass = 0; $pass -lt 2; $pass++) {
    foreach ($t in $d.TablesOfContents) { $t.Update() }
    $d.Fields.Update() | Out-Null
    $d.Repaginate()
  }
  $d.Save()
  $d.ExportAsFixedFormat($pdf, 17)   # wdExportFormatPDF
  Write-Host "pages:" $d.ComputeStatistics(2)
  $d.Close($false)
  Write-Host "saved $docx and $pdf"
} finally {
  $word.Quit()
  [void][Runtime.InteropServices.Marshal]::ReleaseComObject($word)
}
