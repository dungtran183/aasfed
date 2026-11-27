param(
    [ValidateSet(1, 2)]
    [int]$Phase,
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$runner = Join-Path $PSScriptRoot "run_fl_cnn_lstm.py"
$matrix = Join-Path $repo "artifacts\mechanism_study\compression_variants_matrix.csv"
$artifactDir = Join-Path $repo "artifacts\mechanism_study"
$dataDir = Split-Path -Parent $repo

$variants = if ($Phase -eq 1) {
    @(
        @{Name="kappa4"; Extra=@("--clip-mode","adaptive","--clip-kappa","4","--quantization-scope","per-layer")},
        @{Name="kappa8"; Extra=@("--clip-mode","adaptive","--clip-kappa","8","--quantization-scope","per-layer")}
    )
} else {
    @(
        @{Name="static_clip"; Extra=@("--clip-mode","static","--static-clip-threshold","0.01","--clip-kappa","6","--quantization-scope","per-layer")},
        @{Name="global_quant"; Extra=@("--clip-mode","adaptive","--clip-kappa","6","--quantization-scope","global")}
    )
}

$common = @(
    "--data-dir", $dataDir,
    "--backbone", "cnnlstm",
    "--rounds", "100",
    "--local-epochs", "1",
    "--batch-size", "256",
    "--optimizer", "adam",
    "--lr", "0.002",
    "--lr-schedule", "cosine",
    "--min-lr-ratio", "0.01",
    "--rho", "0.3",
    "--bits", "8",
    "--beta", "1",
    "--participation-rate", "1.0",
    "--checkpoint-every", "10",
    "--track-round-metrics",
    "--resume",
    "--fail-fast",
    "--device", "cuda",
    "--torch-threads", "6",
    "--torch-interop-threads", "1"
)

$processes = @()
foreach ($variant in $variants) {
    $prefix = $variant.Name
    $args = @(
        $runner,
        "--run-matrix", $matrix,
        "--output", (Join-Path $artifactDir ($prefix + "_results.csv")),
        "--round-log-dir", (Join-Path $artifactDir ($prefix + "_rounds")),
        "--checkpoint-dir", (Join-Path $artifactDir ($prefix + "_checkpoints")),
        "--size-audit-path", (Join-Path $artifactDir ($prefix + "_size_audit.csv"))
    ) + $variant.Extra + $common
    $processes += Start-Process -FilePath $Python -ArgumentList $args -WorkingDirectory $repo `
        -RedirectStandardOutput (Join-Path $artifactDir ($prefix + ".stdout.log")) `
        -RedirectStandardError (Join-Path $artifactDir ($prefix + ".stderr.log")) `
        -WindowStyle Hidden -PassThru
}

$processes | Select-Object Id, ProcessName
