$ErrorActionPreference = "Stop"

if (Test-Path ".\.venv\Scripts\Activate.ps1") {
  . .\.venv\Scripts\Activate.ps1
}

python src\eval_event.py `
--gt data\sample\gt_events.json `
--pred data\sample\pred_events.json `
--duration 120 `
--out outputs\reports\sample_report.json

python src\dashboard.py `
--report outputs\reports\sample_report.json `
--out_dir outputs\dashboard

Write-Host "Done. Open outputs\dashboard\index.html"