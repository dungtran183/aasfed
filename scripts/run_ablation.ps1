param(
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$runner = Join-Path $PSScriptRoot "run_fl_cnn_lstm.py"
$dataDir = Split-Path -Parent $repo
$artifactDir = Join-Path $repo "artifacts\mechanism_study"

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

$jobs = @(
    @{
        Name = "alpha1"
        Matrix = Join-Path $artifactDir "ablation_alpha1_matrix.csv"
        Output = Join-Path $artifactDir "ablation_alpha1_results.csv"
    },
    @{
        Name = "alpha01"
        Matrix = Join-Path $artifactDir "ablation_alpha01_matrix.csv"
        Output = Join-Path $artifactDir "ablation_alpha01_results.csv"
    }
)

$processes = @()
foreach ($job in $jobs) {
    $args = @(
        $runner,
        "--run-matrix", $job.Matrix,
        "--output", $job.Output,
        "--round-log-dir", (Join-Path $artifactDir ("ablation_" + $job.Name + "_rounds")),
        "--checkpoint-dir", (Join-Path $artifactDir ("ablation_" + $job.Name + "_checkpoints")),
        "--size-audit-path", (Join-Path $artifactDir ("ablation_" + $job.Name + "_size_audit.csv"))
    ) + $common

    $stdout = Join-Path $artifactDir ("ablation_" + $job.Name + ".stdout.log")
    $stderr = Join-Path $artifactDir ("ablation_" + $job.Name + ".stderr.log")
    $processes += Start-Process -FilePath $Python -ArgumentList $args -WorkingDirectory $repo `
        -RedirectStandardOutput $stdout -RedirectStandardError $stderr -WindowStyle Hidden -PassThru
}

$processes | Select-Object Id, ProcessName
