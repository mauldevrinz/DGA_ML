# -*- coding: utf-8 -*-
"""Live & CSV inference wrapper for fpga/deploy_kv260 models (RF, SVM)."""
import json
import mmap
import os
import struct
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PS_DIR = Path(__file__).resolve().parent
MODELS_DIR = PS_DIR.parent / "models"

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

IEC_DESC = {
    "N": "Normal: all gas concentrations are within normal limits",
    "D1": "Low Energy Discharge: H2 and C2H2 are dominant",
    "T1": "Thermal Fault < 700 C: CH4 and C2H4 increase, C2H2 is very low",
    "UNKNOWN": "Pattern outside training data (novelty gate), e.g., non-transformer oil",
    "RE-MEASURE": "Model confidence < 70%, re-measurement recommended",
}

GAS_KEY = {
    "H2": "D1",
    "C2H2": "D1",
    "CH4": "T1",
    "C2H4": "T1",
    "No Fault Gas": "N",
}
GAS_NAMES = list(GAS_KEY.keys())

AVAILABLE_MODELS = ("SNN", "RF", "SVM")
PL_ADDR_MAP = {
    "SNN": 0xA0000000,
    "RF": 0xA0010000,
    "SVM": 0xA0020000,
}
PL_CLASSES = ("D1", "N", "T1")
_BUNDLE_CACHE = {}
_GATE_CACHE = None
_GAS_REF_CACHE = None


def _get_gas_ref():
    global _GAS_REF_CACHE
    if _GAS_REF_CACHE is None:
        ref_path = PS_DIR.parent / "gas_reference.json"
        if ref_path.exists():
            _GAS_REF_CACHE = json.loads(ref_path.read_text(encoding="utf-8"))
    return _GAS_REF_CACHE


def compute_sensor_patterns(feat_dict: dict, gas_ref: dict | None):
    """Compare per-channel R against empirical gas reference (P10, median, P90) vs AIR."""
    target_gases = ("C2H2", "C2H4", "CH4", "H2")
    if not gas_ref or "bounds" not in gas_ref:
        channels = [f"R{i}" for i in range(T.N_MOS) if f"R{i}" in feat_dict]
        summary = {
            g: {
                "supported_count": None,
                "comparable_count": 0,
                "support_pct": None,
                "supporting_sensors": [],
                "pattern_similarity_score": None,
                "indication_confidence": None,
                "status": "Insufficient reference data",
            }
            for g in target_gases
        }
        details = [
            {
                "channel": col,
                "sensor": T.SENSOR[int(col[1:])],
                "response_pct": round(100.0 * float(feat_dict[col]), 2),
                "supported_gases": [],
            }
            for col in channels
        ]
        return summary, details

    bounds = gas_ref["bounds"]
    channels = gas_ref.get("channels") or [f"R{i}" for i in range(T.N_MOS)]
    sensors_map = gas_ref.get("sensors") or {col: T.SENSOR[int(col[1:])] for col in channels}
    air_bounds = bounds.get("AIR", {})
    indications = {col: [] for col in channels}
    summary = {}

    for gas in target_gases:
        g_bounds = bounds.get(gas, {})
        support = []
        comparable = 0
        for col in channels:
            r_val = feat_dict.get(col)
            gb = g_bounds.get(col)
            ab = air_bounds.get(col)
            if r_val is None or np.isnan(r_val) or not gb or not ab:
                continue
            comparable += 1
            if gb["p10"] <= r_val <= gb["p90"]:
                above = gb["median"] > ab["p90"] and r_val > ab["p90"]
                below = gb["median"] < ab["p10"] and r_val < ab["p10"]
                if above or below:
                    indications[col].append(gas)
                    support.append(f"{sensors_map[col]} (R={r_val:+.1%})")

        # Independent pattern similarity score (0-100): 100 * exp(-mean(|R - median| / max(p90 - p10, 1e-6)))
        dists = []
        for col in channels:
            r_val = feat_dict.get(col)
            gb = g_bounds.get(col)
            if r_val is None or np.isnan(r_val) or not gb:
                continue
            scale = max(float(gb["p90"]) - float(gb["p10"]), 1e-6)
            dists.append(abs(float(r_val) - float(gb["median"])) / scale)
        sim_score = round(100.0 * float(np.exp(-np.mean(dists))), 1) if dists else None

        count = len(support) if comparable > 0 else None
        summary[gas] = {
            "supported_count": count,
            "comparable_count": comparable,
            "support_pct": round(100.0 * count / comparable, 1) if comparable > 0 else None,
            "supporting_sensors": support,
            "pattern_similarity_score": sim_score,
            "indication_confidence": None,  # Not calibrated: requires labeled oil/mixture dataset
            "status": "ok" if comparable > 0 else "Insufficient reference data",
        }

    details = [
        {
            "channel": col,
            "sensor": sensors_map.get(col, T.SENSOR[int(col[1:])]),
            "response_pct": round(100.0 * float(feat_dict[col]), 2) if col in feat_dict else None,
            "supported_gases": indications[col],
        }
        for col in channels
    ]
    return summary, details


def summarize_pattern_coverage(fault: str, gas_summary: dict):
    """Summarize reference pattern coverage for D1 (H2, C2H2) and T1 (CH4, C2H4)."""
    if fault == "N":
        return {"status": "Not applicable for N (only D1 and T1)", "coverage": None, "supported": []}
    targets = [g for g, label in GAS_KEY.items() if label == fault]
    if not targets:
        return {"status": "Not yet evaluated: fault decision uncertain", "coverage": None, "supported": []}
    if any(gas_summary.get(g, {}).get("supported_count") is None for g in targets):
        return {"status": "Not yet evaluated: insufficient reference data", "coverage": None, "supported": []}
    supported = [g for g in targets if gas_summary[g]["supported_count"] > 0]
    if len(supported) == len(targets):
        status = "All reference patterns supported"
    elif supported:
        status = "Partial reference patterns supported"
    else:
        status = "No reference patterns supported yet"
    return {
        "status": status,
        "coverage": f"{len(supported)}/{len(targets)} ({', '.join(supported) or '-'})",
        "supported": supported,
    }


def _get_gate():
    global _GATE_CACHE
    if _GATE_CACHE is None:
        for gate_path in (
            PS_DIR.parent / "fault_novelty_gate.joblib",
            MODELS_DIR / "novelty_gate.joblib",
        ):
            if gate_path.exists():
                _GATE_CACHE = joblib.load(gate_path)
                break
    return _GATE_CACHE


def _get_bundle(model_name: str):
    name = (model_name or "RF").upper()
    if name not in AVAILABLE_MODELS:
        raise ValueError(f"Model '{model_name}' tidak tersedia. Pilih: {', '.join(AVAILABLE_MODELS)}")
    if name not in _BUNDLE_CACHE:
        model_path = MODELS_DIR / f"model_{name}.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Model file tidak ditemukan: {model_path}")
        _BUNDLE_CACHE[name] = joblib.load(model_path)
    return name, _BUNDLE_CACHE[name]


def _infer_pl(feat_vec, model_name: str):
    """Run SNN / RF / SVM on KV260 PL via /dev/mem AXI-Lite."""
    if not os.path.exists("/sys/firmware/devicetree/base/axi/fault_snn_top@A0000000"):
        raise RuntimeError(
            "Overlay dga_kv260 belum aktif di PL. Jalankan: sudo ./fpga/load_deploy_kv260.sh"
        )
    base_addr = PL_ADDR_MAP[model_name]
    clean_vec = np.nan_to_num(np.asarray(feat_vec[:28], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
    try:
        mem = mmap.mmap(fd, 0x1000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=base_addr)
        try:
            for idx, val in enumerate(clean_vec):
                mem[0x80 + idx * 4 : 0x84 + idx * 4] = struct.pack("<f", float(val))
            mem[0x00:0x04] = struct.pack("<I", 0x01)  # ap_start
            deadline = time.monotonic() + 2.0
            ctrl = 0
            while time.monotonic() < deadline:
                ctrl = struct.unpack("<I", mem[0x00:0x04])[0]
                if ctrl & 0x06:  # ap_done (0x02) or ap_idle (0x04)
                    break
                time.sleep(0.0001)
            else:
                raise TimeoutError(f"PL IP {model_name} @ 0x{base_addr:08X} timeout (AP_CTRL=0x{ctrl:08X})")
            cls_idx = struct.unpack("<i", mem[0x20:0x24])[0]
            raw_vals = [struct.unpack("<f", mem[0x10 + i * 4 : 0x14 + i * 4])[0] for i in range(3)]
            return cls_idx, raw_vals
        finally:
            mem.close()
    finally:
        os.close(fd)


def infer_recording(sensor_values, model_name: str = "SNN", use_novelty_gate: bool = False) -> dict:
    """Run deploy_kv260 inference on a 2D list of sensor frames (N x >=12)."""
    started = time.monotonic()
    try:
        if not sensor_values or not isinstance(sensor_values, list):
            return {"ok": False, "error": "Data sensor kosong atau format tidak valid"}
        if not isinstance(sensor_values[0], list):
            sensor_values = [sensor_values]
        if len(sensor_values[0]) < T.N_MOS:
            return {
                "ok": False,
                "error": f"Jumlah kanal sensor kurang dari {T.N_MOS} (diterima {len(sensor_values[0])})",
            }

        name = (model_name or "SNN").upper()
        if name not in AVAILABLE_MODELS:
            raise ValueError(f"Model '{model_name}' tidak tersedia. Pilih: {', '.join(AVAILABLE_MODELS)}")

        arr = np.asarray([row[: T.N_MOS] for row in sensor_values], dtype=float)
        df = pd.DataFrame(arr, columns=T.MOS)

        feat_t0 = time.monotonic()
        feat_dict = T.extract_features(df)
        F = pd.DataFrame([feat_dict])
        feature_ms = round((time.monotonic() - feat_t0) * 1000.0, 2)

        feat_cols = [f"S{i}" for i in range(T.N_MOS)] + [f"R{i}" for i in range(T.N_MOS)]
        feat_vec = [feat_dict[c] for c in feat_cols]

        gate = _get_gate()
        exec_target = "PL"
        try:
            cls_idx, raw_vals = _infer_pl(feat_vec, name)
            probs_arr = np.asarray(raw_vals, dtype=float)
            if name == "SNN" or probs_arr.sum() <= 0 or np.any(probs_arr < 0):
                exps = np.exp(probs_arr - np.max(probs_arr))
                probs_arr = exps / exps.sum()
            else:
                probs_arr = probs_arr / probs_arr.sum()
            class_probs = {PL_CLASSES[k]: float(probs_arr[k]) for k in range(3)}
            raw_pred = PL_CLASSES[cls_idx] if 0 <= cls_idx < 3 else max(class_probs, key=class_probs.get)
            conf_val = float(np.max(probs_arr))
            dist = gate.distance(F) if gate is not None else np.array([])
            is_novel = bool(dist[0] > gate.threshold_) if (use_novelty_gate and gate is not None and len(dist)) else False
            if is_novel:
                final_label = "UNKNOWN"
            elif conf_val < 0.60:
                final_label = "RE-MEASURE"
            else:
                final_label = raw_pred
            conf_pct = round(conf_val * 100.0, 2)
        except PermissionError as perm_err:
            if name == "SNN":
                return {"ok": False, "error": f"Akses PL (/dev/mem) ditolak: {perm_err}. Jalankan serial_ws.py dengan sudo."}
            exec_target = "PS (fallback)"
            _, bundle = _get_bundle(name)
            Xm = F[bundle["features"]].values
            model = bundle["model"]
            gate = bundle.get("gate") or gate
            reject_conf = bundle.get("reject_conf", 0.60)
            pred, conf, dist, _status, final = T.decide(model, Xm, gate, F, reject_conf)
            raw_pred = str(pred[0])
            if final_label == "TIDAK DIKENAL":
                final_label = "UNKNOWN"
            elif final_label == "PERLU UKUR ULANG":
                final_label = "RE-MEASURE"
            conf_pct = round(float(conf[0]) * 100.0, 2)
            class_probs = {}
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(Xm)[0]
                class_probs = {str(c): float(probs[k]) for k, c in enumerate(model.classes_)}

        if final_label == "UNKNOWN":
            gas_confidences = {g: 0.0 for g in GAS_NAMES}
        else:
            gas_confidences = {
                g: round(class_probs.get(c, 0.0) * 100.0, 1) for g, c in GAS_KEY.items()
            }

        predicted_gas = max(GAS_NAMES, key=lambda g: gas_confidences[g])
        if final_label in ("UNKNOWN", "RE-MEASURE"):
            predicted_gas = final_label

        latency_ms = round((time.monotonic() - started) * 1000.0, 2)
        res = {
            "ok": True,
            "mode": "hw" if exec_target == "PL" else "sw",
            "model_used": name,
            "execution_target": exec_target,
            "available_models": list(AVAILABLE_MODELS),
            "predicted_fault": final_label,
            "raw_pred": raw_pred,
            "predicted_gas": predicted_gas,
            "predicted_idx": GAS_NAMES.index(predicted_gas) if predicted_gas in GAS_NAMES else -1,
            "confidence": conf_pct,
            "gas_names": GAS_NAMES,
            "gas_confidences": gas_confidences,
            "outputs": [round(gas_confidences[g] / 100.0, 4) for g in GAS_NAMES],
            "class_probabilities": {k: round(v * 100.0, 2) for k, v in class_probs.items()},
            "iec_diagnosis": {
                "fault_code": final_label,
                "fault_name": IEC_DESC.get(final_label, "-"),
                "severity": {"N": "normal", "T1": "warning", "D1": "critical", "UNKNOWN": "unknown"}.get(final_label, "caution"),
                "description": IEC_DESC.get(final_label, "-"),
            },
            "latency_ms": latency_ms,
            "feature_latency_ms": feature_ms,
            "sample_count": len(arr),
        }
        gas_pattern_summary, sensor_pattern_details = compute_sensor_patterns(feat_dict, _get_gas_ref())
        pattern_coverage = summarize_pattern_coverage(final_label, gas_pattern_summary)
        res["gas_pattern_summary"] = gas_pattern_summary
        res["sensor_pattern_details"] = sensor_pattern_details
        res["pattern_coverage"] = pattern_coverage
        if gate is not None and len(dist):
            res["novelty_distance"] = round(float(dist[0]), 2)
            res["novelty_threshold"] = round(float(gate.threshold_), 2)
        return res
    except Exception as exc:
        return {"ok": False, "error": f"deploy_kv260 inference gagal: {exc}"}
