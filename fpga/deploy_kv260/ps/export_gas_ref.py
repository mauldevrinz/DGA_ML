#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline exporter: builds gas_reference.json (P10, median, P90) from cache_fitur_gas.csv."""
import argparse
import json
import sys
import re
from pathlib import Path

import joblib
import pandas as pd

PS_DIR = Path(__file__).resolve().parent
DEPLOY_DIR = PS_DIR.parent
if str(PS_DIR) not in sys.path:
    sys.path.insert(0, str(PS_DIR))

try:
    import torch  # noqa: F401
except ImportError:
    import types
    _torch_stub = types.ModuleType("torch")
    _torch_stub.Tensor = type("Tensor", (), {})
    _torch_stub.cuda = types.SimpleNamespace(is_available=lambda: False)
    _torch_stub.manual_seed = lambda *a, **k: None
    _torch_stub.autograd = types.SimpleNamespace(Function=object)
    _torch_stub.nn = types.ModuleType("torch.nn")
    _torch_stub.nn.Module = object
    sys.modules["torch"] = _torch_stub
    sys.modules["torch.nn"] = _torch_stub.nn

import DGA_ML_GasFault_Training as T  # noqa: E402


METHOD_VERSION = "sensor-gas-weighted-v1"


def _session_key(value):
    name = Path(str(value)).name
    name = re.sub(r"_cycle_\d+.*$", "", name, flags=re.I)
    return re.sub(r"\.(csv|xlsx?)$", "", name, flags=re.I)


def _weights(train, channels, classes):
    """Bounded discrimination x repeatability weights, normalized per gas."""
    groups = train.assign(_session=train.file.map(_session_key)).groupby(["cls", "_session"])[channels].median()
    result = {}
    for gas in ("C2H2", "C2H4", "CH4", "H2"):
        scores = {}
        for channel in channels:
            target = groups.xs(gas, level="cls")[channel].dropna() if gas in groups.index.get_level_values(0) else pd.Series(dtype=float)
            others = groups.loc[groups.index.get_level_values("cls") != gas, channel].dropna()
            if len(target) < 3 or len(others) < 3:
                scores[channel] = 0.0
                continue
            spread = max(float(target.quantile(.9)-target.quantile(.1)), 1e-9)
            sep = abs(float(target.median()-others.median())) / max(spread, float(others.quantile(.9)-others.quantile(.1)), 1e-9)
            scores[channel] = min(sep, 3.0) * min(len(target)/10, 1.0)
        total = sum(scores.values())
        result[gas] = {c: (scores[c]/total if total else 0.0) for c in channels}
    return result


def export_gas_reference(cache_csv: Path, gas_bundle_path: Path | None, out_json: Path) -> Path:
    df = pd.read_csv(cache_csv)
    classes = list(T.TASKS["gas"]["classes"])
    df = df[df["cls"].isin(classes)]

    if gas_bundle_path and gas_bundle_path.exists():
        bundle = joblib.load(gas_bundle_path)
        channels = [c for c in bundle["features"] if c.startswith("R")]
    else:
        channels = [f"R{i}" for i in range(T.N_MOS) if f"R{i}" in df.columns]

    sessions = df.file.map(_session_key)
    train_sessions = sorted(sessions.unique())
    df = df.copy(); df["_session"] = sessions
    df = df.groupby(["cls", "_session"], as_index=False)[channels].median()
    bounds = df.groupby("cls")[channels].quantile([0.1, 0.5, 0.9])
    table = {}
    for cls in classes:
        if cls not in bounds.index.get_level_values(0):
            continue
        table[cls] = {}
        for col in channels:
            p10 = bounds.loc[(cls, 0.1), col]
            p50 = bounds.loc[(cls, 0.5), col]
            p90 = bounds.loc[(cls, 0.9), col]
            if pd.notna(p10) and pd.notna(p50) and pd.notna(p90):
                table[cls][col] = {
                    "p10": float(p10),
                    "median": float(p50),
                    "p90": float(p90),
                }

    payload = {
        "classes": classes,
        "channels": channels,
        "sensors": {col: T.SENSOR[int(col[1:])] for col in channels},
        "bounds": table,
        "weights": _weights(pd.read_csv(cache_csv).query("cls in @classes"), channels, classes),
        "use_weights": False,
        "feature_order": channels,
        "method_version": METHOD_VERSION,
        "training_session_count": len(train_sessions),
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_json


def main():
    ap = argparse.ArgumentParser(description="Export gas reference quantiles (P10, median, P90) for edge.")
    ap.add_argument("--cache-csv", required=True, help="Path to cache_fitur_gas.csv")
    ap.add_argument("--gas-bundle", default=None, help="Optional path to gas/model_SNN.joblib")
    ap.add_argument("--out", default=str(DEPLOY_DIR / "gas_reference.json"), help="Output JSON path")
    args = ap.parse_args()

    out = export_gas_reference(
        Path(args.cache_csv),
        Path(args.gas_bundle) if args.gas_bundle else None,
        Path(args.out),
    )
    print(f"Exported gas reference -> {out}")


if __name__ == "__main__":
    main()
