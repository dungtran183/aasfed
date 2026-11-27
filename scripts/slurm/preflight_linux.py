#!/usr/bin/env python3
"""Fail fast when a DGX checkout or dataset is not Linux/CUDA ready."""

from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--require-ncmapss", type=Path)
    p.add_argument("--allowed-root", type=Path, default=Path("/datastore/uitchain/AASFED"))
    args = p.parse_args()

    if platform.system() != "Linux":
        raise SystemExit(f"DGX preflight requires Linux, got {platform.system()}")
    allowed_root = args.allowed_root.resolve()
    for label, path in (("repo", args.repo), ("data-dir", args.data_dir)):
        raw = str(path)
        if "\\" in raw or (len(raw) > 1 and raw[1] == ":"):
            raise SystemExit(f"{label} is not a POSIX path: {raw}")
        if not path.exists():
            raise SystemExit(f"{label} does not exist: {path}")
        try:
            path.resolve().relative_to(allowed_root)
        except ValueError:
            raise SystemExit(f"{label} escapes allowed root {allowed_root}: {path.resolve()}")

    if args.require_ncmapss is not None:
        try:
            args.require_ncmapss.resolve().relative_to(allowed_root)
        except ValueError:
            raise SystemExit(
                f"N-CMAPSS file escapes allowed root {allowed_root}: "
                f"{args.require_ncmapss.resolve()}"
            )

    required = [args.data_dir / f"{kind}_{subset}.txt"
                for subset in ("FD001", "FD004")
                for kind in ("train", "test", "RUL")]
    missing = [path.as_posix() for path in required if not path.is_file()]
    if missing:
        raise SystemExit("missing C-MAPSS files:\n" + "\n".join(missing))
    if args.require_ncmapss is not None and not args.require_ncmapss.is_file():
        raise SystemExit(f"N-CMAPSS file does not exist: {args.require_ncmapss}")

    import torch
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch cannot see CUDA")
    print(f"[ok] linux={platform.release()} python={sys.version.split()[0]}")
    print(f"[ok] torch={torch.__version__} cuda={torch.version.cuda} gpu={torch.cuda.get_device_name(0)}")
    print(f"[ok] repo={args.repo.resolve().as_posix()}")
    print(f"[ok] data={args.data_dir.resolve().as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
