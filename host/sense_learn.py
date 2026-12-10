"""Learned model of this board's measured pulses.

Each training row is a real covered window with a heart rate and an SpO2.
The model is a shrunk Gaussian on those rows: median and median absolute
deviation scale each measurement, then a covariance with a diagonal shrink
gives a Mahalanobis distance. A later window is kept for learning only when
it sits inside that cloud. No row is synthesized, and hemoglobin is not
given a calibrated value here. That still waits for blood-sample pairs.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
ACCEPTED_PATH = ROOT / "data" / "learn" / "accepted_windows.jsonl"
MODEL_PATH = ROOT / "data" / "learn" / "sense_model.json"

FEATURES = (
    "hr_bpm",
    "ibi_ms",
    "spo2_pct",
    "ratio_R",
    "pi_red_pct",
    "pi_ir_pct",
    "sdnn_ms",
    "rmssd_ms",
)
MIN_ROWS = 12
SHRINK = 0.2
# Recordings written before the host corrected the FIFO word order.
WIRE_ORDER_BEFORE = "20261103-192814"


def _finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def _complete(row):
    if not row or not all(_finite(row.get(key)) for key in FEATURES):
        return False
    return 45.0 <= float(row["hr_bpm"]) <= 150.0 and 70.0 <= float(row["spo2_pct"]) <= 100.0


def usable(features):
    """A window the model is allowed to see."""
    if not _complete(features):
        return False
    red = features.get("dc_red")
    infrared = features.get("dc_ir")
    if not _finite(red) or not _finite(infrared):
        return False
    return float(red) >= 15000 and float(infrared) >= 15000


def _vector(features):
    return [float(features[key]) for key in FEATURES]


def _stamp(path):
    name = Path(path).stem
    if name.startswith("session-"):
        return name.replace("session-", "")
    return ""


def needs_wire_swap(path):
    stamp = _stamp(path)
    return bool(stamp) and stamp < WIRE_ORDER_BEFORE


def rows_from_recording(path, fs_hint=50.0):
    """Accepted feature rows from one real session file."""
    import csv

    from ppg_features import analyze, red_ir_from_wire

    path = Path(path)
    with path.open(newline="", encoding="utf-8") as handle:
        raw = list(csv.DictReader(handle))
    if len(raw) < int(fs_hint * 8):
        return []
    green, wire_red, wire_ir, times = [], [], [], []
    for row in raw:
        try:
            times.append(float(row["t_host_s"]))
            green.append(float(row["green_mV"]))
            wire_red.append(float(row["red"]) if row.get("red") else math.nan)
            wire_ir.append(float(row["ir"]) if row.get("ir") else math.nan)
        except (TypeError, ValueError, KeyError):
            continue
    if len(times) < int(fs_hint * 8):
        return []
    duration = times[-1] - times[0]
    if duration <= 0:
        return []
    fs = (len(times) - 1) / duration
    if not 20.0 <= fs <= 400.0:
        return []
    green = np.asarray(green, dtype=float)
    wire_red = np.asarray(wire_red, dtype=float)
    wire_ir = np.asarray(wire_ir, dtype=float)
    if needs_wire_swap(path):
        red, infrared = red_ir_from_wire(wire_red, wire_ir)
    else:
        red, infrared = wire_red, wire_ir
    length = int(round(12 * fs))
    step = int(round(8 * fs))
    found = []
    start = 0
    while start + length <= green.size:
        features = analyze(green[start : start + length], red[start : start + length], infrared[start : start + length], fs)[
            "features"
        ]
        if usable(features):
            row = {key: round(float(features[key]), 4) for key in FEATURES}
            row["source"] = path.name
            row["t_host_s"] = round(float(times[start]), 3)
            found.append(row)
        start += step
    return found


def harvest(root=ROOT):
    """Rebuild the training file from the session recordings on disk."""
    rows = []
    for path in sorted((Path(root) / "data").glob("session-*.csv")):
        rows.extend(rows_from_recording(path))
    path = ACCEPTED_PATH if root == ROOT else Path(root) / "data" / "learn" / "accepted_windows.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    return rows


def _read_rows(path):
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if _complete(row):
            rows.append(row)
    return rows


def fit_rows(rows):
    """Shrunk Gaussian of the measured rows. Not ready below MIN_ROWS."""
    matrix = [_vector(row) for row in rows if _complete(row)]
    model = {"ready": False, "n": len(matrix), "features": list(FEATURES)}
    if len(matrix) < MIN_ROWS:
        return model
    values = np.asarray(matrix, dtype=float)
    median = np.median(values, axis=0)
    mad = np.median(np.abs(values - median), axis=0)
    mad = np.maximum(mad * 1.4826, 1e-3)
    scaled = (values - median) / mad
    covariance = np.cov(scaled, rowvar=False)
    if covariance.ndim < 2:
        return model
    shrink = (1.0 - SHRINK) * covariance + SHRINK * np.diag(np.diag(covariance))
    shrink = shrink + 1e-4 * np.eye(shrink.shape[0])
    precision = np.linalg.inv(shrink)
    distances = np.einsum("ij,jk,ik->i", scaled, precision, scaled)
    threshold = float(max(chi2.ppf(0.995, values.shape[1]), np.quantile(distances, 0.99)))
    model.update(
        {
            "ready": True,
            "median": [float(item) for item in median],
            "scale": [float(item) for item in mad],
            "precision": [[float(item) for item in row] for row in precision],
            "threshold": threshold,
            "distance_median": float(np.median(distances)),
        }
    )
    return model


def save_model(model, path=MODEL_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model, indent=2), encoding="utf-8")
    return path


def load_model(path=MODEL_PATH):
    path = Path(path)
    if not path.exists():
        return {"ready": False, "n": 0, "features": list(FEATURES)}
    try:
        model = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"ready": False, "n": 0, "features": list(FEATURES)}
    model.setdefault("ready", False)
    return model


def distance(features, model):
    if not model.get("ready") or not usable(features):
        return None
    scale = np.asarray(model["scale"], dtype=float)
    centered = (np.asarray(_vector(features), dtype=float) - np.asarray(model["median"], dtype=float)) / scale
    precision = np.asarray(model["precision"], dtype=float)
    return float(centered @ precision @ centered)


def is_inlier(features, model=None):
    """True when there is not yet a model, or the window belongs to it."""
    model = load_model() if model is None else model
    if not model.get("ready"):
        return True
    value = distance(features, model)
    if value is None:
        return False
    return value <= float(model["threshold"])


def _accepted_path(root):
    if root is None or Path(root) == ROOT:
        return ACCEPTED_PATH
    return Path(root) / "data" / "learn" / "accepted_windows.jsonl"


def _model_path(root):
    if root is None or Path(root) == ROOT:
        return MODEL_PATH
    return Path(root) / "data" / "learn" / "sense_model.json"


def remember_window(features, source="", t_host_s=None, root=None):
    """Keep one measured window when it is usable and inside the learned cloud.

    Returns False when the window is rejected. A model that is not ready yet
    still stores a usable window so it can become ready.
    """
    if not usable(features):
        return False
    accepted = _accepted_path(root)
    model = load_model(_model_path(root))
    if model.get("ready") and not is_inlier(features, model):
        return False
    accepted.parent.mkdir(parents=True, exist_ok=True)
    row = {key: round(float(features[key]), 4) for key in FEATURES}
    row["dc_red"] = round(float(features["dc_red"]), 1)
    row["dc_ir"] = round(float(features["dc_ir"]), 1)
    row["source"] = source
    row["t_host_s"] = None if t_host_s is None else round(float(t_host_s), 3)
    with accepted.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    trained = fit_rows(_read_rows(accepted))
    save_model(trained, _model_path(root))
    return True


def train_from_disk(root=ROOT):
    rows = harvest(root)
    model = fit_rows(rows)
    save_model(model, _model_path(root))
    return model
