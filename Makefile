PYTHON ?= python3
DATA_DIR ?= ..

.PHONY: pycheck selftest matrix matrix-extended matrix-mechanism cnn-lstm-smoke

pycheck:
	$(PYTHON) -m py_compile scripts/*.py scripts/analysis/*.py scripts/blockchain_harness/*.py

selftest:
	cd scripts && $(PYTHON) layerwise_compression.py --selftest
	cd scripts && $(PYTHON) aas_encoder.py --selftest
	cd scripts && $(PYTHON) selftest_aas_basyx_roundtrip.py
	cd scripts && $(PYTHON) selftest_robust_aggregation.py
	cd scripts && $(PYTHON) selftest_runner_stub.py
	$(PYTHON) scripts/blockchain_harness/selftest_harness_parsing.py

matrix:
	$(PYTHON) scripts/generate_run_matrix.py --profile paper --output artifacts/run_matrix_paper.csv --summary-output artifacts/run_matrix_paper_summary.json

matrix-extended:
	$(PYTHON) scripts/generate_run_matrix.py --profile extended --output artifacts/run_matrix_extended.csv --summary-output artifacts/run_matrix_extended_summary.json

matrix-mechanism:
	$(PYTHON) scripts/generate_mechanism_matrices.py

cnn-lstm-smoke: matrix
	$(PYTHON) scripts/run_fl_cnn_lstm.py --run-matrix artifacts/run_matrix_paper.csv --output artifacts/federated_campaign/smoke.csv --round-log-dir artifacts/federated_campaign/smoke_round_logs --data-dir $(DATA_DIR) --families primary_federated --datasets FD001 --alphas 1.0 --seeds 42 --methods FedAvg,AASFed --rounds 2 --local-epochs 1 --max-client-samples 128 --device cuda --amp --track-round-metrics --fail-fast
