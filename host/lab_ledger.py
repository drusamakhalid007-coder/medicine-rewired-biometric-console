"""Real finger readings kept for a later laboratory hemoglobin.

Each row is one covered recording. lab_hb_g_dl stays empty until a blood
draw from that same sitting is typed in. Comparison uses only rows that
have a laboratory value. No laboratory number is invented.
"""

from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean

COLUMNS = (
    "recorded_local",
    "source_file",
    "pi_green_pct",
    "pi_red_pct",
    "pi_ir_pct",
    "dc_red",
    "dc_ir",
    "hb_uncalibrated_g_dl",
    "hb_low_g_dl",
    "hb_high_g_dl",
    "so2_pct",
    "fit_rms",
    "hb_pinned",
    "green_used",
    "mcv_low_fl",
    "mcv_high_fl",
    "mold_volume_fl",
    "hb_at_edge",
    "tree_anemia",
    "tree_size",
    "tree_mentzer_low",
    "tree_mentzer_high",
    "lab_hb_g_dl",
    "lab_drawn_local",
    "note",
)

_KEEP_IF_PRESENT = ("lab_hb_g_dl", "lab_drawn_local", "note")


def ledger_path(root=None):
    base = Path(__file__).resolve().parents[1] if root is None else Path(root)
    return base / "data" / "lab_compare.csv"


def _blank():
    return {column: "" for column in COLUMNS}


def _read(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in COLUMNS})


def _number(value, digits):
    if not isinstance(value, (int, float)):
        return ""
    return f"{float(value):.{digits}f}"


def _yes(value):
    if value is True:
        return "yes"
    if value is False:
        return "no"
    return ""


def row_from_features(features, source_file, recorded_local=""):
    """One real optical reading. Laboratory fields are left empty."""
    row = _blank()
    row["recorded_local"] = recorded_local
    row["source_file"] = source_file
    row["pi_green_pct"] = _number(features.get("pi_green_pct"), 3)
    row["pi_red_pct"] = _number(features.get("pi_red_pct"), 3)
    row["pi_ir_pct"] = _number(features.get("pi_ir_pct"), 3)
    row["dc_red"] = _number(features.get("dc_red"), 0)
    row["dc_ir"] = _number(features.get("dc_ir"), 0)
    row["hb_uncalibrated_g_dl"] = _number(features.get("model_hb_uncalibrated_g_dl"), 2)
    row["hb_low_g_dl"] = _number(features.get("model_hb_low_g_dl"), 2)
    row["hb_high_g_dl"] = _number(features.get("model_hb_high_g_dl"), 2)
    row["so2_pct"] = _number(features.get("model_so2_pct"), 1)
    row["fit_rms"] = _number(features.get("model_fit_rms"), 3)
    row["hb_pinned"] = _yes(features.get("model_trusted"))
    row["green_used"] = _yes(features.get("model_green_used"))
    row["mcv_low_fl"] = _number(features.get("model_mcv_low_fl"), 0)
    row["mcv_high_fl"] = _number(features.get("model_mcv_high_fl"), 0)
    row["mold_volume_fl"] = _number(features.get("mold_volume_fl"), 1)
    row["hb_at_edge"] = _yes(features.get("model_hb_at_edge"))
    row["tree_anemia"] = features.get("tree_anemia") or ""
    row["tree_size"] = features.get("tree_size") or ""
    row["tree_mentzer_low"] = _number(features.get("tree_mentzer_low"), 1)
    row["tree_mentzer_high"] = _number(features.get("tree_mentzer_high"), 1)
    return row


def upsert_reading(features, source_file, recorded_local="", root=None):
    """Insert or refresh one real reading. A laboratory value already stored is kept."""
    if not features or "model_hb_uncalibrated_g_dl" not in features:
        return None
    path = ledger_path(root)
    rows = _read(path)
    fresh = row_from_features(features, source_file, recorded_local)
    replaced = False
    for index, old in enumerate(rows):
        if old.get("source_file") != source_file:
            continue
        for column in _KEEP_IF_PRESENT:
            if old.get(column):
                fresh[column] = old[column]
        rows[index] = fresh
        replaced = True
        break
    if not replaced:
        rows.append(fresh)
    _write(path, rows)
    return path


def _float(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def comparison(root=None):
    """Bias and absolute error against laboratory hemoglobin. Empty until a lab value is entered."""
    rows = []
    for row in _read(ledger_path(root)):
        optical = _float(row.get("hb_uncalibrated_g_dl"))
        lab = _float(row.get("lab_hb_g_dl"))
        if optical is None or lab is None:
            continue
        rows.append((optical, lab, optical - lab))
    if not rows:
        return {"n": 0}
    errors = [item[2] for item in rows]
    summary = {
        "n": len(rows),
        "bias_g_dl": mean(errors),
        "mae_g_dl": mean(abs(error) for error in errors),
    }
    if len(rows) >= 3:
        optical_mean = mean(item[0] for item in rows)
        lab_mean = mean(item[1] for item in rows)
        num = sum((item[0] - optical_mean) * (item[1] - lab_mean) for item in rows)
        den_o = sum((item[0] - optical_mean) ** 2 for item in rows) ** 0.5
        den_l = sum((item[1] - lab_mean) ** 2 for item in rows) ** 0.5
        if den_o > 0 and den_l > 0:
            summary["correlation"] = num / (den_o * den_l)
    return summary


def attach_laboratory(source_file, lab_g_dl, drawn_local="", note="", root=None):
    """Store one blood-sample hemoglobin, in g/dL, against an optical reading already on file.

    The number has to be typed from a blood sample. Nothing here invents one.
    """
    lab = float(lab_g_dl)
    if not 3.0 <= lab <= 25.0:
        raise ValueError("blood-sample hemoglobin must be between 3 and 25 g/dL")
    path = ledger_path(root)
    rows = _read(path)
    for row in rows:
        if row.get("source_file") != source_file:
            continue
        row["lab_hb_g_dl"] = f"{lab:.2f}"
        row["lab_drawn_local"] = drawn_local or row.get("lab_drawn_local") or ""
        if note:
            row["note"] = note
        _write(path, rows)
        return path
    return None


def learned_hemoglobin(optical_g_dl, at_edge=False, root=None):
    """Map the optical fit toward blood-sample hemoglobin already typed into the ledger.

    One interior pair learns a constant offset. Two or more learn a straight
    line by least squares. A reading parked on the 7 or 22 g/dL search wall
    is not used to train, and it is not rewritten into a calibrated number.
    With no usable blood sample, g_dl stays empty.
    """
    pairs = []
    skipped_edge = 0
    for row in _read(ledger_path(root)):
        optical = _float(row.get("hb_uncalibrated_g_dl"))
        lab = _float(row.get("lab_hb_g_dl"))
        if optical is None or lab is None:
            continue
        if (row.get("hb_at_edge") or "").strip().lower() == "yes":
            skipped_edge += 1
            continue
        pairs.append((optical, lab))
    result = {
        "n": len(pairs),
        "skipped_edge": skipped_edge,
        "g_dl": None,
        "scale": None,
        "offset_g_dl": None,
    }
    if at_edge or optical_g_dl is None or not pairs:
        return result
    optical_value = float(optical_g_dl)
    if not (optical_value == optical_value):  # NaN
        return result
    if len(pairs) == 1:
        scale = 1.0
        offset = pairs[0][1] - pairs[0][0]
    else:
        optical_mean = mean(item[0] for item in pairs)
        lab_mean = mean(item[1] for item in pairs)
        variance = sum((item[0] - optical_mean) ** 2 for item in pairs)
        if variance < 1e-6:
            scale = 1.0
            offset = lab_mean - optical_mean
        else:
            scale = sum((item[0] - optical_mean) * (item[1] - lab_mean) for item in pairs) / variance
            offset = lab_mean - scale * optical_mean
    result["scale"] = float(scale)
    result["offset_g_dl"] = float(offset)
    result["g_dl"] = float(scale * optical_value + offset)
    return result
