#!/usr/bin/env python3
"""Docker-free checks of the Fabric benchmark harness helpers."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fabric_transaction_benchmark as h  # noqa: E402


def main() -> int:
    ok = "2026-01-01 [chaincodeCmd] ClientWait -> txid [abc] committed with status (VALID) at peer0:7051"
    bad = "Error: transaction invalidated with status (MVCC_READ_CONFLICT)"
    phantom = "Error: transaction invalidated with status (PHANTOM_READ_CONFLICT)"
    assert h.parse_validation_code(ok, 0) == "VALID"
    assert h.parse_validation_code(bad, 1) == "MVCC_READ_CONFLICT"
    assert h.parse_validation_code(phantom, 1) == "PHANTOM_READ_CONFLICT"
    assert h.parse_validation_code("Error: Incorrect number of params", 1) == "CLIENT_ERROR"
    assert h.parse_validation_code("", 0) == "VALID"
    m = h.HEIGHT_RE.search('Blockchain info: {"height":42,"currentBlockHash":"x"}')
    assert m and int(m.group(1)) == 42
    print("[ok] harness parsing")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
