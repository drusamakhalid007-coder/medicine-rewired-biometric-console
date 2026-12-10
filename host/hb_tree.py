"""Anemia tree from hemoglobin and MCV.

Adult cutoffs follow the WHO 2024 haemoglobin guideline for ages 15–65:
non-pregnant women under 12.0 g/dL, men under 13.0 g/dL; severe under
8.0 g/dL; moderate from 8.0 to just under 11.0; mild from 11.0 until the
sex-specific line. The guideline does not add a separate cutoff by ancestry.
Child and pregnancy lines, and the elevation adjustment, live in blood_refs
and are not applied here, because this sensor does not know age, pregnancy,
or the town of residence. Cell size follows the laboratory morphology split:
microcytic under 80 fL, normocytic 80–100 fL, macrocytic over 100 fL. That
80 fL line is a convention; some healthy-adult intervals start just under it.
The Mentzer index is MCV divided by the red-cell count and is only a screen
on the microcytic branch: under 13 leans toward thalassemia trait, 13 or
above toward iron deficiency. This sensor does not measure ferritin, a
reticulocyte count, or B12.
"""

from __future__ import annotations

MCV_MICRO = 80.0
MCV_MACRO = 100.0
HB_SEVERE = 8.0
HB_MODERATE = 11.0
HB_WOMEN = 12.0
HB_MEN = 13.0
MENTZER_LINE = 13.0


def hematocrit_pct(hb_g_dl, mchc_g_dl):
    return hb_g_dl / mchc_g_dl * 100.0


def red_cell_count(hb_g_dl, mcv_fl, mchc_g_dl):
    """Millions of red cells per microlitre. Hct / MCV with the usual unit factor."""
    return 10.0 * hematocrit_pct(hb_g_dl, mchc_g_dl) / mcv_fl


def mentzer_index(hb_g_dl, mcv_fl, mchc_g_dl):
    return mcv_fl / red_cell_count(hb_g_dl, mcv_fl, mchc_g_dl)


def _samples(low, high, edges):
    points = [low, high]
    for edge in edges:
        if low < edge < high:
            points.append(edge - 1e-6)
            points.append(edge)
    return points


def _one_label(low, high, label):
    names = {label(point) for point in _samples(low, high, (HB_SEVERE, HB_MODERATE, HB_WOMEN, HB_MEN, MCV_MICRO, MCV_MACRO))}
    if len(names) == 1:
        return names.pop()
    return "open"


def _women_band(hb):
    if hb < HB_SEVERE:
        return "severe"
    if hb < HB_MODERATE:
        return "moderate"
    if hb < HB_WOMEN:
        return "mild"
    return "none"


def _men_band(hb):
    if hb < HB_SEVERE:
        return "severe"
    if hb < HB_MODERATE:
        return "moderate"
    if hb < HB_MEN:
        return "mild"
    return "none"


def _size(mcv):
    if mcv < MCV_MICRO:
        return "micro"
    if mcv <= MCV_MACRO:
        return "normo"
    return "macro"


def _anemia_vs_both(hb):
    women = hb < HB_WOMEN
    men = hb < HB_MEN
    if women and men:
        return "under 12"
    if not women and not men:
        return "over 13"
    return "12 to 13"


def classify(hb_low, hb_high, mcv_low, mcv_high, mchc_g_dl=33.0):
    """Place a hemoglobin span and an MCV span on the tree.

    A label is 'open' when the span crosses a cutoff, so the pulses do not
    choose one branch. Counts and the Mentzer index are the low and high
    corners of that same rectangle.
    """
    if hb_low <= 0 or hb_high < hb_low or mcv_low <= 0 or mcv_high < mcv_low or mchc_g_dl <= 0:
        raise ValueError("hemoglobin, MCV, and MCHC spans must be positive")
    anemia = _one_label(hb_low, hb_high, _anemia_vs_both)
    women = _one_label(hb_low, hb_high, _women_band)
    men = _one_label(hb_low, hb_high, _men_band)
    if women == men and women != "open":
        severity = women
    elif women == "none" and men == "none":
        severity = "none"
    else:
        severity = "open"
    size = _one_label(mcv_low, mcv_high, _size)
    mentzer_corners = (
        mentzer_index(hb_high, mcv_low, mchc_g_dl),
        mentzer_index(hb_low, mcv_high, mchc_g_dl),
    )
    mentzer_low = min(mentzer_corners)
    mentzer_high = max(mentzer_corners)
    if mentzer_high < MENTZER_LINE:
        mentzer_screen = "under 13"
    elif mentzer_low >= MENTZER_LINE:
        mentzer_screen = "13 or more"
    else:
        mentzer_screen = "open"
    rbc_corners = (
        red_cell_count(hb_low, mcv_high, mchc_g_dl),
        red_cell_count(hb_high, mcv_low, mchc_g_dl),
    )
    if anemia != "under 12":
        nxt = "tree waits"
    elif size == "micro":
        nxt = "ferritin"
    elif size == "normo":
        nxt = "reticulocytes"
    elif size == "macro":
        nxt = "B12, folate"
    else:
        nxt = "no size branch"
    return {
        "tree_anemia": anemia,
        "tree_severity": severity,
        "tree_size": size,
        "tree_mentzer_low": float(mentzer_low),
        "tree_mentzer_high": float(mentzer_high),
        "tree_mentzer_screen": mentzer_screen,
        "tree_rbc_low": float(min(rbc_corners)),
        "tree_rbc_high": float(max(rbc_corners)),
        "tree_hct_low_pct": float(hematocrit_pct(hb_low, mchc_g_dl)),
        "tree_hct_high_pct": float(hematocrit_pct(hb_high, mchc_g_dl)),
        "tree_next": nxt,
    }
