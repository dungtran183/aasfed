# AASFed

Code for the paper "AASFed: Semantic Interoperability and Robust Federated Synchronization for Industrial Digital Twins" (Future Generation Computer Systems, under review).

## Layout

```text
scripts/            federated training, AAS encoder, compression, robust aggregation
scripts/analysis/   data-free analyses (envelope sizes, mask, clip, aggregator, thresholds)
scripts/blockchain_harness/   Hyperledger Fabric benchmark (MVCC, scalability, WAN)
chaincode/          Fabric chaincode: composite-key registry (safe) and single-key baseline (naive)
fabric_scaffold/    Docker Compose network, channel, deployment, and netem scripts
configs/            hyperparameters used in the paper
results/            run matrices and result tables reported in the paper
```

## Setup

```bash
pip install -r requirements.txt
make selftest
```

Download the NASA C-MAPSS data (FD001 to FD004) into `CMAPSSData/`. N-CMAPSS DS02 is optional.

## Reproduce

```bash
python scripts/prepare_cmapss_data.py --data-dir CMAPSSData --subset FD001 --window-size 30 --max-rul 125 --num-clients 10 --alpha 1.0 --seed 42
make matrix
python scripts/run_full_campaign.py --help
```

Mechanism study (ten seeds): `make matrix-mechanism`, then `scripts/run_ablation.ps1`, `scripts/run_compression_variants.ps1`, and `scripts/run_fang_attack.ps1`.

Fabric experiments: start the network in `fabric_scaffold/`, then run the scripts in `scripts/blockchain_harness/`.
