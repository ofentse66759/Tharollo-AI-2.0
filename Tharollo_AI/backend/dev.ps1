$ErrorActionPreference = 'Stop'

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$modelDir = Join-Path $repoRoot 'AIWhisperers_project\backend\model notebook\AI whisper EDA data\final_models'
$dataset = Join-Path $repoRoot 'AIWhisperers_project\backend\model notebook\AI whisper EDA data\Cleaned_Master_Dataset.csv'

if (-not $env:THAROLLO_MODEL_DIR) { $env:THAROLLO_MODEL_DIR = $modelDir }
if (-not $env:THAROLLO_DATASET_PATH) { $env:THAROLLO_DATASET_PATH = $dataset }

$python = Join-Path $env:USERPROFILE 'anaconda3\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    $command = Get-Command python -ErrorAction SilentlyContinue
    if ($command -and $command.Source -notlike '*\Microsoft\WindowsApps\*') {
        $python = $command.Source
    } else {
        throw 'Python was not found. Install the backend requirements in your Python environment, then set the Python executable in this script.'
    }
}

Push-Location $repoRoot
try {
    & $python -m uvicorn backend.main:app --app-dir (Join-Path $repoRoot 'Tharollo_AI') --host 127.0.0.1 --port 8000 --reload
} finally {
    Pop-Location
}
