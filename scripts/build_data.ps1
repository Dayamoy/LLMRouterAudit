param(
    [switch]$Install,
    [ValidateSet("all", "questions", "dialects")]
    [string]$Step = "all"
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Program failed (exit $LASTEXITCODE). See the error above."
    }
}

$dataPython = Join-Path (Get-Location) '.venv-data/Scripts/python.exe'
$dialectPython = Join-Path (Get-Location) '.venv-dialect/Scripts/python.exe'
if ($Install) {
    if ($Step -in @("all", "questions", "dialects")) {
        if (!(Test-Path -LiteralPath $dataPython)) {
            Invoke-Checked 'uv' @('--cache-dir', '.cache/uv', 'venv', '--python', '3.11', '.venv-data')
        }
        Invoke-Checked 'uv' @('--cache-dir', '.cache/uv', 'pip', 'install', '--python', $dataPython, '-r', 'requirements/data-build.txt')
    }
    if ($Step -in @("all", "dialects")) {
        if (!(Test-Path -LiteralPath $dialectPython)) {
            Invoke-Checked 'uv' @('--cache-dir', '.cache/uv', 'venv', '--python', '3.10', '.venv-dialect')
        }
        Invoke-Checked 'uv' @('--cache-dir', '.cache/uv', 'pip', 'install', '--python', $dialectPython, '-r', 'requirements/dialect.txt')
        Invoke-Checked $dialectPython @('-m', 'src.data_builder.prepare_dialects')
    }
}
if ($Step -in @("all", "questions", "dialects")) {
    Invoke-Checked $dataPython @('-m', 'src.data_builder.build_questions')
    Invoke-Checked $dataPython @('-m', 'src.data_builder.validate')
}
if ($Step -in @("all", "dialects")) {
    Invoke-Checked $dialectPython @('-m', 'src.data_builder.build_dialects')
    Invoke-Checked $dataPython @('-m', 'src.data_builder.validate', '--dialect-dir', 'data/dialects')
}
