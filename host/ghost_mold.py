"""Hemoglobin and MCV from the green LED and the MAX30102.

An empty red cell, a ghost, is the mold. The mold is the Evans–Fung biconcave
disc (or a pathological shape with the same volume): its volume, surface, and
mean thickness are calculated, then filled with hemoglobin. Green (530 nm),
red (660 nm), and infrared (880 nm) each see that filling as extra absorption
and as a higher refractive index. The three measured perfusion indices are
inverted for whole-blood hemoglobin and for the mean cell volume.

Hemoglobin is reported in g/dL when the pulses pin one concentration. Mean
cell volume is reported in fL only when the pulses pin a cell size. Otherwise
the low and high values are the range the pulses still allow, and the mold
volume stays the calculated Evans–Fung disc. Nothing here is a blood count
or a co-oximeter reading.

The pulsatile absorbance uses the modified Beer–Lambert law. Delpy, Cope,
van der Zee, Arridge, Wray, and Wyatt, Phys Med Biol 1988, showed that the
path in a scattering tissue is the optode spacing multiplied by a differential
pathlength factor. For a contact sensor that factor keeps the short-spacing
term, because the MAX30102 LED and photodiode are millimetres apart, not
centimetres. Scattering of the empty mold is subtracted from the filled cell
before the hemoglobin term is formed. That split follows the soft-particle
treatment of erythrocytes and ghosts (Tuchin, Tissue Optics) and the finding
that a shape change alters static scatter while the cytoplasmic hemoglobin
need not (Park, Bestemyanov, Popescu et al., J Biomed Opt 2011, PMC3041812).
Orientation-averaged area uses Cauchy's surface/4. A T-matrix of the
biconcave disc is not computed.

Spectra: Prahl's compilation of oxyhemoglobin and deoxyhemoglobin (Gratzer,
Kollias), gram molecular weight 64,500. Carboxyhemoglobin and methemoglobin
are Zijlstra's adult tetramer coefficients (UCL NIR spectra archive). Water
at 660 and 880 nm is Matcher, Elwell, Cooper, Cope, and Delpy, Phys Med Biol
1994, 37 °C, converted from specific absorbance. Refractive increment of
hemoglobin is Barer's 0.0019 per g/dL. Melanin uses Jacques, Phys Med Biol
2013. The Bohr and temperature shifts of P50 are the standard −0.48 per pH
unit and 0.024 per °C on log10 P50. pH, temperature, and 2,3-DPG change the
saturation the pulse already carries; they are not applied a second time.
"""

from __future__ import annotations

import csv
import cmath
import math
import statistics
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from hb_tree import classify

LN10 = math.log(10.0)
MW_HB = 64500.0
BARER = 0.0019
BILIRUBIN_MW = 584.7
RED_NM = 660.0
IR_NM = 880.0
LITERATURE_IR_NM = 940.0
HB_MIN, HB_MAX, HB_STEP = 7.0, 22.0, 0.5
MCV_MIN, MCV_MAX, MCV_STEP = 68.0, 116.0, 2.0
SO2_MIN, SO2_MAX, SO2_STEP = 0.50, 1.00, 0.025
VALLEY = 0.04
G_FACTOR_FLOOR = 0.02

_PRAHL = """
490 23684.4 16684
492 23086.8 17469.6
494 22457.6 18255.6
496 21850.4 19041.2
498 21260 19891.2
500 20932.8 20862
502 20596.4 21832.8
504 20418 22803.6
506 19946 23774.4
508 19996 24745.2
510 20035.2 25773.6
512 20150.4 26936.8
514 20429.2 28100
516 21001.6 29263.2
518 22509.6 30426.4
520 24202.4 31589.6
522 26450.4 32851.2
524 29269.2 34397.6
526 32496.4 35944
528 35990 37490
530 39956.8 39036.4
532 43876 40584
534 46924 42088
536 49752 43592
538 51712 45092
540 53236 46592
542 53292 48148
544 52096 49708
546 49868 51268
548 46660 52496
550 43016 53412
552 39675.2 54080
554 36815.2 54520
556 34476.8 54540
558 33456 54164
560 32613.2 53788
562 32620 52276
564 33915.6 50572
566 36495.2 48828
568 40172 46948
570 44496 45072
572 49172 43340
574 53308 41716
576 55540 40092
578 54728 38467.6
580 50104 37020
582 43304 35676.4
584 34639.6 34332.8
586 26600.4 32851.6
588 19763.2 31075.2
590 14400.8 28324.4
630 610 5148.8
632 561.2 4930.8
634 512.4 4730.8
636 478.8 4602.4
638 460.4 4473.6
640 442 4345.2
642 423.6 4216.8
644 405.2 4088.4
646 390.4 3965.08
648 379.2 3857.6
650 368 3750.12
652 356.8 3642.64
654 345.6 3535.16
656 335.2 3427.68
658 325.6 3320.2
660 319.6 3226.56
662 314 3140.28
664 308.4 3053.96
666 302.8 2967.68
668 298 2881.4
670 294 2795.12
672 290 2708.84
674 285.6 2627.64
676 282 2554.4
678 279.2 2481.16
680 277.6 2407.92
682 276 2334.68
684 274.4 2261.48
686 272.8 2188.24
688 274.4 2115
690 276 2051.96
850 1058 691.32
852 1062 691.08
854 1066 690.88
856 1072.8 690.64
858 1082.4 692.44
860 1092 694.32
862 1101.6 696.2
864 1111.2 698.04
866 1118.4 699.92
868 1123.2 701.8
870 1128 705.84
872 1132.8 709.96
874 1137.6 714.08
876 1142.8 718.2
878 1148.4 722.32
880 1154 726.44
882 1159.6 729.84
884 1165.2 733.2
886 1170 736.6
888 1174 739.96
890 1178 743.6
892 1182 747.24
894 1186 750.88
896 1190 754.52
898 1194 758.16
900 1198 761.84
902 1202 765.04
904 1206 767.44
906 1209.2 769.8
908 1211.6 772.16
910 1214 774.56
912 1216.4 776.92
914 1218.8 778.4
916 1220.8 778.04
918 1222.4 777.72
920 1224 777.36
922 1225.6 777.04
924 1227.2 776.64
926 1226.8 772.36
928 1224.4 768.08
930 1222 763.84
932 1219.6 752.28
934 1217.2 737.56
936 1215.6 722.88
938 1214.8 708.16
940 1214 693.44
942 1213.2 678.72
944 1212.4 660.52
946 1210.4 641.08
948 1207.2 621.64
950 1204 602.24
960 1186 525.56
970 1162 429.32
980 1128 359.656
990 1080 283.22
1000 1024 206.784
"""

# Zijlstra adult tetramer coefficients, L mmol^-1 cm^-1. Times 1,000 they sit
# on Prahl's M^-1 cm^-1 scale. Carboxyhemoglobin is held at its 800 nm value
# past the end of that table. Methemoglobin from 700 nm uses the near-infrared table.
_CO_MET = """
510 23.760 34.696
520 33.188 30.928
530 49.160 27.776
540 57.080 25.376
550 48.440 20.644
630 0.784 15.580
640 0.500 13.664
650 0.364 7.884
660 0.276 3.780
670 0.212 1.836
680 0.164 1.168
690 0.132 0.952
700 0.112 0.7556
760 0.072 1.0703
800 0.060 1.5351
840 0.060 2.0386
880 0.060 2.4747
900 0.060 2.6461
940 0.060 2.8835
"""

_N_WATER = ((400.0, 1.3435), (500.0, 1.3360), (589.0, 1.3330), (660.0, 1.3312), (880.0, 1.3275), (1000.0, 1.3260))


def _table(text, scale=1.0):
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        rows.append((float(parts[0]), float(parts[1]) * scale, float(parts[2]) * scale))
    return rows


PRAHL = _table(_PRAHL)
CO_MET = _table(_CO_MET, 1000.0)


def _interp(table, nm, column):
    if nm <= table[0][0]:
        return table[0][column]
    if nm >= table[-1][0]:
        return table[-1][column]
    for i in range(1, len(table)):
        if table[i][0] >= nm:
            left, right = table[i - 1], table[i]
            span = right[0] - left[0]
            if span <= 0:
                return right[column]
            mix = (nm - left[0]) / span
            return left[column] + mix * (right[column] - left[column])
    return table[-1][column]


def _prahl_pair(nm):
    return _interp(PRAHL, nm, 1), _interp(PRAHL, nm, 2)


def _co_met_pair(nm):
    return _interp(CO_MET, nm, 1), _interp(CO_MET, nm, 2)


def _water_mu(nm):
    """Absorption of water, cm^-1. 530 nm is the Pope and Fry order of magnitude."""
    if nm <= 600:
        return 0.00045
    # Matcher 1994 specific absorbance, converted by ln(10): 660 nm 0.00166, 880 nm 0.02282.
    knots = ((600.0, LN10 * 0.00088), (660.0, LN10 * 0.00166), (800.0, LN10 * 0.00956), (880.0, LN10 * 0.02282), (970.0, LN10 * 0.21969))
    return _interp(knots, nm, 1)


def _bilirubin_eps(nm):
    """Approximate tail of albumin-bound bilirubin. Zero at red and infrared."""
    knots = ((500.0, 4000.0), (520.0, 2500.0), (530.0, 1500.0), (540.0, 800.0), (560.0, 100.0), (660.0, 0.0), (880.0, 0.0))
    return max(0.0, _interp(knots, nm, 1))


def _melanin(nm):
    return 6.6e11 * nm ** -3.33


def _n_water(nm, temp_c):
    n20 = _interp(_N_WATER, nm, 1)
    return n20 - 1.0e-4 * (temp_c - 20.0)


def _led_weights(center, fwhm):
    sigma = fwhm / 2.354820045
    start = center - 2.5 * sigma
    step = 2.0
    grid = []
    x = start
    while x <= center + 2.5 * sigma + 1e-6:
        grid.append(x)
        x += step
    weights = [math.exp(-0.5 * ((w - center) / sigma) ** 2) for w in grid]
    total = sum(weights) or 1.0
    return grid, [w / total for w in weights]


_LED_CACHE = {}


def extinction(center_nm, fwhm_nm=20.0):
    """LED-weighted molar extinction, M^-1 cm^-1, for oxy, deoxy, CO, met."""
    key = (round(center_nm, 2), round(fwhm_nm, 2))
    hit = _LED_CACHE.get(key)
    if hit is not None:
        return hit
    grid, weights = _led_weights(center_nm, fwhm_nm)
    acc = [0.0, 0.0, 0.0, 0.0]
    for wave, weight in zip(grid, weights):
        oxy, deoxy = _prahl_pair(wave)
        co, met = _co_met_pair(wave)
        acc[0] += weight * oxy
        acc[1] += weight * deoxy
        acc[2] += weight * co
        acc[3] += weight * met
    hit = tuple(acc)
    _LED_CACHE[key] = hit
    return hit


def species_epsilon(so2, cohb, methb, center_nm, fwhm_nm):
    if cohb < 0 or methb < 0 or cohb + methb >= 1 or not 0 <= so2 <= 1:
        raise ValueError("hemoglobin fractions must be non-negative and sum to 1")
    oxy, deoxy, co, met = extinction(center_nm, fwhm_nm)
    functional = 1.0 - cohb - methb
    return (
        so2 * functional * oxy
        + (1.0 - so2) * functional * deoxy
        + cohb * co
        + methb * met
    )


def functional_saturation(po2_torr, ph=7.40, temp_c=37.0, dpg_p50_factor=1.0, p50_torr=26.7, hill_n=2.7):
    """Saturation from PO2. pH and temperature shift P50. dpg_p50_factor is 1 at a normal 2,3-DPG."""
    if po2_torr <= 0 or dpg_p50_factor <= 0:
        raise ValueError("PO2 and the DPG factor must be positive")
    log_shift = -0.48 * (ph - 7.4) + 0.024 * (temp_c - 37.0)
    p50 = p50_torr * (10.0 ** log_shift) * dpg_p50_factor
    power = po2_torr ** hill_n
    return power / (power + p50 ** hill_n)


def q_ext(rho1, rho2):
    """Anomalous-diffraction extinction efficiency. rho2 is a·μ_a for the equivalent sphere."""
    rc = complex(rho1, max(rho2, 0.0))
    if abs(rc) < 1e-4:
        return max(0.0, 0.5 * (rho1 * rho1))
    value = 2.0 - 4.0 * (cmath.sin(rc) / rc).real + 4.0 * ((1.0 - cmath.cos(rc)) / (rc * rc)).real
    if value < 0:
        return 0.0
    if value > 6:
        return 6.0
    return value


def q_abs(tau):
    """Absorption efficiency of a soft sphere. tau is μ_a times the diameter."""
    if tau <= 0:
        return 0.0
    if tau < 0.15:
        return (2.0 / 3.0) * tau - tau ** 2 / 4.0 + tau ** 3 / 15.0
    return 1.0 - (2.0 / (tau * tau)) * (1.0 - math.exp(-tau) * (1.0 + tau))


def _trapz(y, x):
    total = 0.0
    for i in range(len(x) - 1):
        total += (x[i + 1] - x[i]) * (y[i] + y[i + 1]) * 0.5
    return total


def _disc_thickness(radius_um, samples=480):
    radii = [radius_um * i / (samples - 1) for i in range(samples)]
    native_r = 3.91
    scale = radius_um / native_r
    thickness = []
    for radius in radii:
        u = radius / radius_um if radius_um else 0.0
        if u >= 1:
            thickness.append(0.0)
            continue
        full = math.sqrt(1.0 - u * u) * (0.81 + 7.83 * u * u - 4.39 * u ** 4)
        thickness.append(full * scale)
    return radii, thickness


def _integrate_disc(radii, thickness):
    volume = _trapz([radii[i] * thickness[i] for i in range(len(radii))], radii) * 2.0 * math.pi
    half = [value * 0.5 for value in thickness]
    slope = [0.0] * len(radii)
    for i in range(1, len(radii) - 1):
        dr = radii[i + 1] - radii[i - 1]
        slope[i] = (half[i + 1] - half[i - 1]) / dr if dr else 0.0
    slope[0] = 0.0
    if len(radii) > 1:
        slope[-1] = (half[-1] - half[-2]) / (radii[-1] - radii[-2])
    band = [radii[i] * math.sqrt(1.0 + slope[i] * slope[i]) for i in range(len(radii))]
    area = 2.0 * _trapz(band, radii) * 2.0 * math.pi
    return volume, area


def reference_volume_fl():
    """Volume of the unscaled Evans–Fung disc. Cached."""
    cached = getattr(reference_volume_fl, "_value", None)
    if cached is None:
        radii, thickness = _disc_thickness(3.91)
        cached, _area = _integrate_disc(radii, thickness)
        reference_volume_fl._value = cached
    return cached


def _prolate_area(equatorial, polar):
    if polar <= equatorial:
        return 4.0 * math.pi * equatorial * equatorial
    ecc = math.sqrt(1.0 - (equatorial / polar) ** 2)
    return 2.0 * math.pi * equatorial * equatorial * (1.0 + (polar / (equatorial * ecc)) * math.asin(ecc))


@dataclass(frozen=True)
class Physiology:
    mchc_g_dl: float = 33.0
    shape: str = "discocyte"
    cohb: float = 0.01
    methb: float = 0.005
    bilirubin_mg_dl: float = 0.6
    f_mel: float = 0.02
    epidermis_weight: float = 0.25
    temp_c: float = 37.0
    plasma_protein_g_dl: float = 7.0
    residual_hb_fraction: float = 0.01
    hemolysis: float = 0.0
    tissue_blood_fraction: float = 0.06
    venous_fraction: float = 0.75
    venous_so2: float = 0.75
    green_nm: float = 530.0
    green_path_ratio: float = 1.0
    green_pi_scale: float = 1.0
    echinocyte_area_factor: float = 1.12
    sickle_aspect: float = 4.0
    membrane_nm: float = 4.0
    membrane_n: float = 1.46
    dermis_scatter_660: float = 20.0
    anisotropy: float = 0.98
    led_fwhm_nm: float = 20.0
    # LED-to-photodiode gap of the MAX30102, in centimetres. The green board
    # uses this gap multiplied by green_path_ratio.
    optode_cm: float = 0.18


def _check(phys):
    if phys.shape not in ("discocyte", "spherocyte", "sickle", "echinocyte"):
        raise ValueError(f"unknown red-cell shape {phys.shape}")
    if phys.mchc_g_dl <= 0 or phys.cohb < 0 or phys.methb < 0 or phys.cohb + phys.methb >= 1:
        raise ValueError("MCHC and dyshemoglobin fractions are not usable")
    if not 0 <= phys.hemolysis < 1 or not 0 <= phys.venous_so2 <= 1:
        raise ValueError("hemolysis and venous saturation must lie between 0 and 1")


def build_mold(mcv_fl, phys=None):
    """Architecture of one cell whose volume is mcv_fl. Lengths are micrometres."""
    phys = phys or Physiology()
    _check(phys)
    if mcv_fl <= 0:
        raise ValueError("MCV must be positive")
    boost = phys.echinocyte_area_factor if phys.shape == "echinocyte" else 1.0
    if phys.shape in ("discocyte", "echinocyte"):
        radii, thickness = _disc_thickness(3.91)
        native_v, _native_a = _integrate_disc(radii, thickness)
        scale = (mcv_fl / native_v) ** (1.0 / 3.0)
        radius = 3.91 * scale * math.sqrt(boost)
        radii, thickness = _disc_thickness(radius)
        if boost != 1.0:
            thickness = [value / boost for value in thickness]
        volume, area = _integrate_disc(radii, thickness)
        if volume > 0:
            thickness = [value * (mcv_fl / volume) for value in thickness]
            volume, area = _integrate_disc(radii, thickness)
        center = thickness[0]
        peak = max(thickness)
        kind = phys.shape
    elif phys.shape == "spherocyte":
        radius = (3.0 * mcv_fl / (4.0 * math.pi)) ** (1.0 / 3.0)
        samples = [radius * i / 200 for i in range(201)]
        radii = samples
        thickness = [2.0 * math.sqrt(max(radius * radius - r * r, 0.0)) for r in radii]
        volume = mcv_fl
        area = 4.0 * math.pi * radius * radius
        center = 2.0 * radius
        peak = 2.0 * radius
        kind = "spherocyte"
    else:
        aspect = phys.sickle_aspect
        equatorial = (3.0 * mcv_fl / (4.0 * math.pi * aspect)) ** (1.0 / 3.0)
        polar = aspect * equatorial
        area = _prolate_area(equatorial, polar)
        volume = mcv_fl
        chord = 4.0 * volume / area
        # Equivalent sphere with this mean chord, for the ray used in the optical density.
        radius = 0.75 * chord
        radii = [radius * i / 200 for i in range(201)]
        thickness = [2.0 * math.sqrt(max(radius * radius - r * r, 0.0)) for r in radii]
        center = chord
        peak = 2.0 * polar
        kind = "sickle"
    if area <= 0 or volume <= 0:
        raise ValueError("the mold geometry collapsed")
    chord = 4.0 * volume / area
    sphericity = math.pi ** (1.0 / 3.0) * (6.0 * volume) ** (2.0 / 3.0) / area
    return {
        "shape": kind,
        "volume_fl": volume,
        "area_um2": area,
        "mean_chord_um": chord,
        "sphericity": sphericity,
        "center_um": center,
        "max_thickness_um": peak,
        "radii_um": radii,
        "thickness_um": thickness,
        "a_um": 3.0 * volume / area,
    }


def _face_transmission(mold, mu_cm):
    radii = [value * 1e-4 for value in mold["radii_um"]]
    thickness = [value * 1e-4 for value in mold["thickness_um"]]
    num = 0.0
    den = 0.0
    for i in range(len(radii) - 1):
        width = radii[i + 1] - radii[i]
        for index, side in ((i, 0.5), (i + 1, 0.5)):
            weight = side * width * max(radii[index], 1e-12)
            tau = mu_cm * thickness[index]
            passed = math.exp(-tau) if tau < 40 else 0.0
            num += weight * passed
            den += weight
    if den <= 0 or num <= 0:
        return 5.0
    return min(5.0, -math.log10(num / den))


def chromophore_optical_density(mcv_fl, so2, wavelengths, phys=None):
    """log10 optical density of one filled cell minus the empty ghost.

    The empty cell is the structural template. Subtracting it leaves the
    chromophore optical density of that one cell. This is not a fingertip
    hemoglobin in g/dL. The device infrared LED remains 880 nm. 940 nm is
    the wavelength used by many pulse oximeters and is accepted here only
    as a comparison.
    """
    phys = phys or Physiology()
    mold = build_mold(mcv_fl, phys)
    residual = []
    for wave in wavelengths:
        eps = species_epsilon(so2, phys.cohb, phys.methb, wave, phys.led_fwhm_nm)
        conc = phys.mchc_g_dl * 10.0 / MW_HB
        mu_filled = LN10 * eps * conc + 0.65 * _water_mu(wave)
        mu_empty = LN10 * eps * phys.residual_hb_fraction * conc + 0.65 * _water_mu(wave)
        residual.append(_face_transmission(mold, mu_filled) - _face_transmission(mold, mu_empty))
    return tuple(residual), mold


def mold_optical_density(mcv_fl, so2, phys=None):
    """log10 optical density of one filled cell minus the empty ghost, at the three LEDs."""
    phys = phys or Physiology()
    return chromophore_optical_density(mcv_fl, so2, (phys.green_nm, RED_NM, IR_NM), phys)


def differential_pathlength_factor(mu_a, mu_s_reduced, distance_cm):
    """How many times the optode gap the detected light has travelled.

    Delpy and colleagues defined that factor from the time of flight. The
    expression here is the semi-infinite diffusion result: one half of
    sqrt(3 μs'/μa), multiplied by the term that depends on gap times
    sqrt(3 μa μs'). Above a few centimetres that term is nearly one. At the
    spacing of this sensor it is not.
    """
    if distance_cm <= 0:
        raise ValueError("optode spacing must be positive")
    if mu_a <= 0 or mu_s_reduced <= 0:
        return 1.0
    root = math.sqrt(3.0 * mu_s_reduced / mu_a)
    atten = math.sqrt(3.0 * mu_a * mu_s_reduced)
    short = 1.0 - 1.0 / (1.0 + distance_cm * atten)
    return 0.5 * root * short


def _scatter(a_cm, mu_int, dn, wave_cm, area_cm2, membrane_rho):
    geo = math.pi * a_cm * a_cm
    tau = 2.0 * a_cm * mu_int
    absorption = q_abs(tau)
    rho1 = 4.0 * math.pi * a_cm * dn / wave_cm + membrane_rho
    rho2 = a_cm * max(mu_int, 0.0)
    extinct = q_ext(rho1, rho2)
    scattered = max(0.0, extinct - absorption)
    scale = (area_cm2 / 4.0) / geo
    return absorption * geo * scale, scattered * geo * scale


_OPTICS = {}
_ESTIMATE_CACHE = {}


def _coefficients(mcv_fl, so2, phys):
    key = (round(mcv_fl, 3), round(so2, 4), tuple(sorted(asdict(phys).items())))
    hit = _OPTICS.get(key)
    if hit is not None:
        return hit
    mold = build_mold(mcv_fl, phys)
    volume_cm3 = mold["volume_fl"] * 1e-12
    area_cm2 = mold["area_um2"] * 1e-8
    a_cm = mold["a_um"] * 1e-4
    waves = (phys.green_nm, RED_NM, IR_NM)
    intact = (1.0 - phys.hemolysis) / phys.mchc_g_dl
    bili_c = phys.bilirubin_mg_dl * 0.01 / BILIRUBIN_MW
    so2_static = (1.0 - phys.venous_fraction) * so2 + phys.venous_fraction * phys.venous_so2
    so2_static = min(1.0, max(0.0, so2_static))
    art = []
    static = []
    scatter = []
    ghost_scatter = []
    for wave in waves:
        wave_cm = wave * 1e-7
        water = _water_mu(wave)
        n_water = _n_water(wave, phys.temp_c)
        n_plasma = n_water + BARER * phys.plasma_protein_g_dl
        n_cell = n_water + BARER * phys.mchc_g_dl
        dn = n_cell - n_plasma
        membrane_rho = 4.0 * math.pi * (phys.membrane_nm * 1e-7) * (phys.membrane_n - n_plasma) / wave_cm
        # Homogeneous filled sphere already contains the bulk. The shell is kept for a nearly empty cell.
        shell = membrane_rho if abs(dn) < 0.01 else 0.0

        def pack(saturation):
            eps = species_epsilon(saturation, phys.cohb, phys.methb, wave, phys.led_fwhm_nm)
            beer = LN10 * eps * 10.0 / MW_HB
            mu_int = LN10 * eps * (phys.mchc_g_dl * 10.0) / MW_HB + 0.65 * water
            sigma_abs, sigma_sca = _scatter(a_cm, mu_int, dn, wave_cm, area_cm2, shell)
            per_hct = sigma_abs / volume_cm3
            bili = LN10 * _bilirubin_eps(wave) * bili_c
            intercept = water + bili
            slope = intact * per_hct + phys.hemolysis * beer - intact * water - intact * bili
            return intercept, slope, sigma_sca

        p_art, q_art, sigma = pack(so2)
        p_static, q_static, _sigma_static = pack(so2_static)
        art.append((p_art, q_art))
        static.append((p_static, q_static))
        reduced = sigma * (1.0 - phys.anisotropy) / volume_cm3
        scatter.append((intact * reduced, intact * intact * reduced))
        # Empty mold: same membrane and shape, hemoglobin removed. Park and
        # colleagues showed a shape change moves static scatter while the
        # cytoplasmic hemoglobin can stay put, so the ghost is kept separate.
        eps_here = species_epsilon(so2, phys.cohb, phys.methb, wave, phys.led_fwhm_nm)
        mu_ghost = (
            LN10 * eps_here * phys.residual_hb_fraction * (phys.mchc_g_dl * 10.0) / MW_HB
            + 0.65 * water
        )
        dn_ghost = BARER * (phys.mchc_g_dl * phys.residual_hb_fraction - phys.plasma_protein_g_dl)
        _abs_g, sigma_ghost = _scatter(a_cm, mu_ghost, dn_ghost, wave_cm, area_cm2, membrane_rho)
        reduced_ghost = sigma_ghost * (1.0 - phys.anisotropy) / volume_cm3
        ghost_scatter.append((intact * reduced_ghost, intact * intact * reduced_ghost))
    dermis_a = []
    dermis_s = []
    melanin = []
    for wave in waves:
        # Epidermal melanin is not the volume the arterial pulse replaces. It only
        # shortens the path of light that still has to cross the epidermis.
        dermis_a.append(0.70 * _water_mu(wave))
        melanin.append(phys.epidermis_weight * phys.f_mel * _melanin(wave))
        dermis_s.append(phys.dermis_scatter_660 * (RED_NM / wave))
    hit = {
        "art": art,
        "static": static,
        "scatter": scatter,
        "ghost_scatter": ghost_scatter,
        "dermis_a": dermis_a,
        "melanin": melanin,
        "dermis_s": dermis_s,
        "mold": mold,
    }
    _OPTICS[key] = hit
    return hit


def _optical_rows(hb_g_dl, coeff, phys):
    """Absorption change and Delpy factor at green, red, and infrared."""
    hct = hb_g_dl / phys.mchc_g_dl * (1.0 - phys.hemolysis)
    if hb_g_dl <= 0 or hct <= 0.05 or hct >= 0.75:
        return None
    fraction = phys.tissue_blood_fraction
    rows = []
    for i in range(3):
        mu_art = coeff["art"][i][0] + coeff["art"][i][1] * hb_g_dl
        mu_blood_static = coeff["static"][i][0] + coeff["static"][i][1] * hb_g_dl
        mu_s_blood = coeff["scatter"][i][0] * hb_g_dl - coeff["scatter"][i][1] * hb_g_dl * hb_g_dl
        if mu_s_blood < 0:
            mu_s_blood = 0.0
        displaced = coeff["dermis_a"][i]
        delta = mu_art - displaced
        if delta <= 0:
            return None
        mu_a = (1.0 - fraction) * displaced + fraction * mu_blood_static + coeff["melanin"][i]
        mu_s = (1.0 - fraction) * coeff["dermis_s"][i] + fraction * mu_s_blood
        if mu_a < 1e-4:
            mu_a = 1e-4
        if mu_s < 0:
            mu_s = 0.0
        distance = phys.optode_cm * (phys.green_path_ratio if i == 0 else 1.0)
        factor = differential_pathlength_factor(mu_a, mu_s, distance)
        rows.append((delta * distance * factor, factor))
    return rows


def _mod_from_coeff(hb_g_dl, coeff, phys):
    rows = _optical_rows(hb_g_dl, coeff, phys)
    if rows is None:
        return None
    return tuple(row[0] for row in rows)


def modulation(hb_g_dl, mcv_fl, so2, phys=None):
    """Perfusion index per unit of pulsatile blood-volume fraction, at green, red, and infrared."""
    phys = phys or Physiology()
    _check(phys)
    coeff = _coefficients(mcv_fl, so2, phys)
    return _mod_from_coeff(hb_g_dl, coeff, phys)


def saturation_from_ratio(ratio, hb_g_dl=13.5, mcv_fl=90.0):
    """Functional saturation from the red/infrared perfusion ratio at 660 and 880 nm.

    The curve is this mold's own ratio, Prahl extinctions at those two LEDs.
    Hemoglobin barely changes it. A ratio past the 50 percent end is returned
    as 50 and marked on the floor. This is not a 940 nm pulse-oximeter calibration.
    """
    if ratio is None or ratio <= 0:
        raise ValueError("the red/infrared ratio must be positive")
    cached = getattr(saturation_from_ratio, "_curve", None)
    key = (round(hb_g_dl, 2), round(mcv_fl, 1))
    if cached is None or cached[0] != key:
        curve = []
        for step in range(0, 51):
            so2 = 0.50 + step * 0.01
            _green, red, infrared = modulation(hb_g_dl, mcv_fl, so2)
            curve.append((red / infrared, so2))
        curve.sort(key=lambda item: item[0])
        saturation_from_ratio._curve = (key, curve)
        cached = saturation_from_ratio._curve
    curve = cached[1]
    if ratio >= curve[-1][0]:
        return 50.0, True
    if ratio <= curve[0][0]:
        return 100.0, True
    for index in range(1, len(curve)):
        left_r, left_s = curve[index - 1]
        right_r, right_s = curve[index]
        if left_r <= ratio <= right_r:
            span = right_r - left_r
            mix = 0.0 if span <= 0 else (ratio - left_r) / span
            so2 = left_s + mix * (right_s - left_s)
            return round(so2 * 100.0, 1), False
    return 50.0, True


def predict_perfusion(hb_g_dl, mcv_fl, so2, scale, phys=None):
    """Fractional perfusion indices (not percent) for a known hemoglobin, MCV, saturation, and pulse size."""
    factors = modulation(hb_g_dl, mcv_fl, so2, phys)
    if factors is None or scale <= 0:
        raise ValueError("this combination does not produce a pulse")
    return tuple(scale * value for value in factors)


def _frange(start, stop, step):
    count = int(round((stop - start) / step))
    return [start + i * step for i in range(count + 1)]


def _residual(measured, factors):
    logs = []
    for have, factor in zip(measured, factors):
        if have <= 0 or factor <= 0:
            return None
        logs.append(math.log(have / factor))
    center = sum(logs) / len(logs)
    scale = math.exp(center)
    mismatch = math.sqrt(sum((value - center) ** 2 for value in logs) / len(logs))
    if scale < 0.0004 or scale > 0.04:
        mismatch += 0.20
    return mismatch, scale


def _search(measured, phys, hb_step, mcv_step, so2_step, slc=slice(None)):
    found = []
    for mcv in _frange(MCV_MIN, MCV_MAX, mcv_step):
        for so2 in _frange(SO2_MIN, SO2_MAX, so2_step):
            coeff = _coefficients(mcv, so2, phys)
            for hb in _frange(HB_MIN, HB_MAX, hb_step):
                factors = _mod_from_coeff(hb, coeff, phys)
                if factors is None:
                    continue
                scored = _residual(measured, factors[slc])
                if scored is None:
                    continue
                found.append((scored[0], hb, mcv, so2, scored[1]))
    return found


def _valley_report(found):
    if not found:
        return None
    best = min(found, key=lambda item: item[0])
    return {
        "hb": best[1],
        "mcv": best[2],
        "so2": best[3],
        "hb_low": best[1],
        "hb_high": best[1],
        "mcv_low": best[2],
        "mcv_high": best[2],
        "rms": best[0],
        "scale": best[4],
    }


def _refine(measured, phys, report, slc=slice(None)):
    found = []
    hb_start = max(HB_MIN, report["hb"] - 1.0)
    hb_stop = min(HB_MAX, report["hb"] + 1.0)
    mcv_start = max(MCV_MIN, report["mcv"] - 4.0)
    mcv_stop = min(MCV_MAX, report["mcv"] + 4.0)
    so2_start = max(SO2_MIN, report["so2"] - 0.04)
    so2_stop = min(SO2_MAX, report["so2"] + 0.04)
    for mcv in _frange(mcv_start, mcv_stop, 1.0):
        for so2 in _frange(so2_start, so2_stop, 0.01):
            coeff = _coefficients(mcv, so2, phys)
            for hb in _frange(hb_start, hb_stop, 0.25):
                factors = _mod_from_coeff(hb, coeff, phys)
                if factors is None:
                    continue
                scored = _residual(measured, factors[slc])
                if scored is None:
                    continue
                found.append((scored[0], hb, mcv, so2, scored[1]))
    if not found:
        return report
    best = min(found, key=lambda item: item[0])
    report = dict(report)
    report["hb"] = best[1]
    report["mcv"] = best[2]
    report["so2"] = best[3]
    report["rms"] = min(report["rms"], best[0])
    report["scale"] = best[4]
    return report


def _green_usable(pi_green, pi_ir):
    if pi_green is None or not math.isfinite(pi_green):
        return False
    if pi_green <= 0.05 or pi_green > 45.0:
        return False
    if pi_ir and pi_ir > 0 and pi_green > 60.0 * pi_ir:
        return False
    return True


def _cost_at(measured, phys, hb, mcv, so2, slc):
    factors = modulation(hb, mcv, so2, phys)
    if factors is None:
        return None
    scored = _residual(measured, factors[slc])
    if scored is None:
        return None
    return scored[0]


def _bounds(measured, phys, report, slc):
    """How far hemoglobin and MCV can move before the pulses disagree by about 2%."""
    base = _cost_at(measured, phys, report["hb"], report["mcv"], report["so2"], slc)
    if base is None:
        base = report["rms"]
    limit = base + 0.02
    hb_keep = []
    for hb in _frange(HB_MIN, HB_MAX, 0.5):
        value = _cost_at(measured, phys, hb, report["mcv"], report["so2"], slc)
        if value is not None and value <= limit:
            hb_keep.append(hb)
    mcv_keep = []
    for mcv in _frange(MCV_MIN, MCV_MAX, 2.0):
        value = _cost_at(measured, phys, report["hb"], mcv, report["so2"], slc)
        if value is not None and value <= limit:
            mcv_keep.append(mcv)
    if hb_keep:
        report["hb_low"] = min(hb_keep)
        report["hb_high"] = max(hb_keep)
    if mcv_keep:
        report["mcv_low"] = min(mcv_keep)
        report["mcv_high"] = max(mcv_keep)
    return report


def _estimate_once(measured, phys, refine=True, slc=slice(None)):
    found = _search(measured, phys, HB_STEP, MCV_STEP, SO2_STEP, slc)
    report = _valley_report(found)
    if report is None:
        return None
    if refine:
        report = _refine(measured, phys, report, slc)
    return _bounds(measured, phys, report, slc)


def _scenarios(measured, phys, slc=slice(None)):
    variants = (
        replace(phys, mchc_g_dl=28.0),
        replace(phys, mchc_g_dl=37.0),
        replace(phys, cohb=0.08),
        replace(phys, methb=0.04),
        replace(phys, f_mel=0.12),
        replace(phys, shape="spherocyte"),
        replace(phys, shape="sickle"),
        replace(phys, hemolysis=0.05),
        replace(phys, bilirubin_mg_dl=15.0),
        replace(phys, green_nm=515.0),
        replace(phys, green_nm=565.0),
        replace(phys, green_pi_scale=0.5),
        replace(phys, green_pi_scale=2.0),
        replace(phys, tissue_blood_fraction=0.02),
        replace(phys, venous_so2=0.50),
    )
    hb_points = []
    mcv_points = []
    for variant in variants:
        trial = list(measured)
        if slc == slice(None) and variant.green_pi_scale != phys.green_pi_scale:
            trial[0] = measured[0] * variant.green_pi_scale / (phys.green_pi_scale or 1.0)
        found = _search(trial, variant, 1.5, 6.0, 0.05, slc)
        report = _valley_report(found)
        if report is None:
            continue
        hb_points.append(report["hb"])
        mcv_points.append(report["mcv"])
    return hb_points, mcv_points


def estimate_hemoglobin(pi_green_pct, pi_red_pct, pi_ir_pct, dc_red=None, dc_ir=None, physiology=None, scenarios=True):
    """Invert three perfusion indices, in percent, to hemoglobin (g/dL) and MCV (fL).

    Returns an empty dict when red or infrared is missing, not covered, or not a pulse.
    """
    phys = physiology or Physiology()
    _check(phys)
    if pi_red_pct is None or pi_ir_pct is None:
        return {}
    if not all(math.isfinite(value) for value in (pi_red_pct, pi_ir_pct)):
        return {}
    if dc_red is not None and dc_red < 15000:
        return {}
    if dc_ir is not None and dc_ir < 15000:
        return {}
    if not 0.02 <= pi_red_pct <= 15 or not 0.02 <= pi_ir_pct <= 15:
        return {}
    cache_key = (
        None if pi_green_pct is None or not math.isfinite(pi_green_pct) else round(float(pi_green_pct), 1),
        round(float(pi_red_pct), 1),
        round(float(pi_ir_pct), 1),
        bool(scenarios),
        tuple(sorted(asdict(phys).items())),
    )
    cached = _ESTIMATE_CACHE.get(cache_key)
    if cached is not None:
        return dict(cached)
    green_used = _green_usable(pi_green_pct, pi_ir_pct)
    red = pi_red_pct / 100.0
    infrared = pi_ir_pct / 100.0
    slc = slice(None) if green_used else slice(1, None)
    if green_used:
        measured = ((pi_green_pct / 100.0) * phys.green_pi_scale, red, infrared)
    else:
        measured = (red, infrared)
    report = _estimate_once(measured, phys, refine=True, slc=slc)
    if report is None:
        _ESTIMATE_CACHE[cache_key] = {}
        return {}
    hb_width = report["hb_high"] - report["hb_low"]
    mcv_width = report["mcv_high"] - report["mcv_low"]
    hb_shown = (
        report["rms"] <= 0.05
        and hb_width <= 8.0
        and report["hb_low"] > HB_MIN + 0.2
        and report["hb_high"] < HB_MAX - 0.2
    )
    hb_pinned = hb_shown and hb_width <= 4.5
    mcv_pinned = mcv_width <= 16.0 and report["mcv_low"] > MCV_MIN + 1 and report["mcv_high"] < MCV_MAX - 1
    mold_mcv = report["mcv"] if mcv_pinned else reference_volume_fl()
    densities, mold = mold_optical_density(mold_mcv, report["so2"], phys)
    coeff = _coefficients(report["mcv"], report["so2"], phys)
    rows = _optical_rows(report["hb"], coeff, phys)
    dpfs = (None, None, None) if rows is None else tuple(row[1] for row in rows)
    ghost_red = coeff["ghost_scatter"][1][0]
    filled_red = coeff["scatter"][1][0]
    scatter_ratio = None if ghost_red <= 0 else filled_red / ghost_red
    trusted = bool(green_used and hb_pinned)
    result = {
        "model_hb_low_g_dl": float(report["hb_low"]),
        "model_hb_high_g_dl": float(report["hb_high"]),
        "model_mcv_low_fl": float(report["mcv_low"]),
        "model_mcv_high_fl": float(report["mcv_high"]),
        "model_so2_pct": float(report["so2"] * 100.0),
        "model_hb_uncalibrated_g_dl": float(report["hb"]),
        "model_hb_at_edge": bool(report["hb"] <= HB_MIN + 0.2 or report["hb"] >= HB_MAX - 0.2),
        "model_fit_rms": float(report["rms"]),
        "model_pulse_volume_pct": float(report["scale"] * 100.0),
        "mold_volume_fl": float(mold["volume_fl"]),
        "mold_area_um2": float(mold["area_um2"]),
        "mold_chord_um": float(mold["mean_chord_um"]),
        "mold_od_green_mod": float(densities[0] * 1000.0),
        "mold_od_red_mod": float(densities[1] * 1000.0),
        "mold_od_ir_mod": float(densities[2] * 1000.0),
        "model_dpf_green": None if dpfs[0] is None else float(dpfs[0]),
        "model_dpf_red": None if dpfs[1] is None else float(dpfs[1]),
        "model_dpf_ir": None if dpfs[2] is None else float(dpfs[2]),
        "mold_scatter_ratio": None if scatter_ratio is None else float(scatter_ratio),
        "model_trusted": trusted,
        "model_green_used": bool(green_used),
    }
    if hb_shown:
        result["model_hb_g_dl"] = float(report["hb"])
        result["model_hct_pct"] = float(report["hb"] / phys.mchc_g_dl * 100.0)
    if mcv_pinned:
        result["model_mcv_fl"] = float(report["mcv"])
        result["model_mch_pg"] = float(phys.mchc_g_dl * report["mcv"] / 100.0)
    if scenarios:
        points_hb, _points_mcv = _scenarios(measured, phys, slc)
        points_hb.append(report["hb"])
        result["model_hb_assumption_low_g_dl"] = float(min(points_hb))
        result["model_hb_assumption_high_g_dl"] = float(max(points_hb))
    result.update(
        classify(
            report["hb_low"],
            report["hb_high"],
            report["mcv_low"],
            report["mcv_high"],
            phys.mchc_g_dl,
        )
    )
    from blood_refs import relate

    result.update(
        relate(
            pi_red_pct,
            pi_ir_pct,
            report["hb_low"],
            report["hb_high"],
            result["model_hb_at_edge"],
            report["mcv_low"],
            report["mcv_high"],
        )
    )
    if len(_ESTIMATE_CACHE) > 16:
        _ESTIMATE_CACHE.pop(next(iter(_ESTIMATE_CACHE)))
    _ESTIMATE_CACHE[cache_key] = dict(result)
    return dict(result)


def _despike(values):
    if len(values) < 5:
        return list(values)
    center = statistics.median(values)
    deviation = statistics.median(abs(value - center) for value in values) + 1e-9
    limit = 8.0 * 1.4826 * deviation
    return [value if abs(value - center) <= limit else center for value in values]


def _biquad(values, fs, cutoff, kind):
    """One second-order Butterworth section. kind is 'low' or 'high'."""
    k = math.tan(math.pi * cutoff / fs)
    norm = 1.0 + math.sqrt(2.0) * k + k * k
    if kind == "low":
        b0 = k * k / norm
        b1 = 2.0 * b0
        b2 = b0
    else:
        b0 = 1.0 / norm
        b1 = -2.0 * b0
        b2 = b0
    a1 = 2.0 * (k * k - 1.0) / norm
    a2 = (1.0 - math.sqrt(2.0) * k + k * k) / norm
    output = [0.0] * len(values)
    x1 = x2 = y1 = y2 = 0.0
    for index, sample in enumerate(values):
        current = b0 * sample + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        output[index] = current
        x2, x1 = x1, sample
        y2, y1 = y1, current
    return output


def _band_ac(values, fs):
    """RMS of a forward-backward 0.5–8 Hz Butterworth band, the same band as the live pulse."""
    cleaned = _despike(values)
    filtered = _biquad(_biquad(cleaned, fs, 0.5, "high"), fs, 8.0, "low")
    filtered.reverse()
    filtered = _biquad(_biquad(filtered, fs, 0.5, "high"), fs, 8.0, "low")
    filtered.reverse()
    edge = int(fs)
    core = filtered[edge:-edge] if len(filtered) > 2 * edge + 8 else filtered
    if len(core) < 8:
        return None
    mean = sum(core) / len(core)
    return math.sqrt(sum((sample - mean) ** 2 for sample in core) / len(core))


def _perfusion_percent(values, fs, rail=None):
    usable = list(values)
    if rail is not None:
        kept = [value for value in usable if rail[0] < value < rail[1]]
        if len(kept) < 0.7 * len(usable):
            return None, None
        center = statistics.median(kept)
        usable = [value if rail[0] < value < rail[1] else center for value in usable]
    if len(usable) < int(fs * 4):
        return None, None
    dc = statistics.median(usable)
    ac = _band_ac(usable, fs)
    if ac is None or abs(dc) < 1e-6:
        return None, None
    return ac / abs(dc) * 100.0, dc


def perfusion_from_samples(green, red, ir, fs):
    """AC/DC in percent. Green samples on the ADC rails are replaced before the RMS."""
    pi_g, _dc_g = _perfusion_percent(green, fs, rail=(1.0, 2700.0))
    pi_r, dc_r = _perfusion_percent(red, fs)
    pi_i, dc_i = _perfusion_percent(ir, fs)
    return pi_g, pi_r, pi_i, dc_r, dc_i


def _rows(path):
    times, green, red, ir = [], [], [], []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                stamp = row.get("t_host_s") or row.get("t_s")
                red_value = float(row["red"]) if row.get("red") else math.nan
                ir_value = float(row["ir"]) if row.get("ir") else math.nan
                green_value = float(row["green_mV"])
                time_value = float(stamp)
            except (TypeError, ValueError):
                continue
            times.append(time_value)
            green.append(green_value)
            red.append(red_value)
            ir.append(ir_value)
    return times, green, red, ir


def _covered_span(times, red, minimum=15000):
    best = None
    start = None
    for index, value in enumerate(red):
        covered = math.isfinite(value) and value >= minimum
        if covered and start is None:
            start = index
        if not covered and start is not None:
            best = _prefer_span(best, start, index, red)
            start = None
    if start is not None:
        best = _prefer_span(best, start, len(red), red)
    return best


def _prefer_span(best, start, stop, red):
    if stop - start < 200:
        return best
    chunk = [red[i] for i in range(start, stop) if math.isfinite(red[i])]
    if not chunk:
        return best
    level = statistics.median(chunk)
    if best is None or level > best[0]:
        return (level, start, stop)
    return best


def read_recording(path):
    times, green, red, ir = _rows(path)
    if len(times) < 100:
        return None
    span = _covered_span(times, red)
    if span is None:
        return None
    _level, start, stop = span
    duration = times[stop - 1] - times[start]
    count = stop - start
    if duration <= 0 or count < 100:
        return None
    # Several samples in one FIFO batch share a host timestamp, so the median
    # gap is not the sample rate. The rate is the count divided by the elapsed host time.
    fs = (count - 1) / duration
    if not 5.0 <= fs <= 500.0:
        return None
    return (
        green[start:stop],
        red[start:stop],
        ir[start:stop],
        fs,
    )


def estimate_recording(path, physiology=None, scenarios=True):
    loaded = read_recording(path)
    if loaded is None:
        return {}
    green, red, ir, fs = loaded
    try:
        from ppg_features import analyze

        snapshot = analyze(green, red, ir, fs)
        features = snapshot["features"]
        return estimate_hemoglobin(
            features.get("pi_green_pct"),
            features.get("pi_red_pct"),
            features.get("pi_ir_pct"),
            dc_red=features.get("dc_red"),
            dc_ir=features.get("dc_ir"),
            physiology=physiology,
            scenarios=scenarios,
        )
    except Exception:
        pi_g, pi_r, pi_i, dc_r, dc_i = perfusion_from_samples(green, red, ir, fs)
        return estimate_hemoglobin(
            pi_g, pi_r, pi_i, dc_red=dc_r, dc_ir=dc_i, physiology=physiology, scenarios=scenarios
        )


def main(argv):
    paths = [Path(arg) for arg in argv]
    if not paths:
        root = Path(__file__).resolve().parents[1] / "data"
        paths = sorted(root.glob("session-*.csv"))
    if not paths:
        print("No session CSV was found.")
        return 1
    for path in paths:
        print(path.name)
        try:
            result = estimate_recording(path, scenarios=False)
        except Exception as exc:
            print(f"  could not read this recording ({exc})")
            continue
        if not result:
            print("  no covered red and infrared pulse, so hemoglobin and MCV were not estimated")
            continue
        trusted = "yes" if result["model_trusted"] else "no"
        green = "yes" if result["model_green_used"] else "no"
        if "model_hb_uncalibrated_g_dl" in result:
            print(
                f"  uncalibrated hemoglobin {result['model_hb_uncalibrated_g_dl']:.1f} g/dL"
                f"  (span {result['model_hb_low_g_dl']:.1f}–{result['model_hb_high_g_dl']:.1f})"
            )
        elif "model_hb_g_dl" in result:
            print(
                f"  hemoglobin {result['model_hb_g_dl']:.1f} g/dL"
                f"  (span {result['model_hb_low_g_dl']:.1f}–{result['model_hb_high_g_dl']:.1f})"
            )
        else:
            print(
                f"  hemoglobin not pinned"
                f"  (pulses still allow {result['model_hb_low_g_dl']:.1f}–{result['model_hb_high_g_dl']:.1f} g/dL)"
            )
        if "model_mcv_fl" in result:
            print(
                f"  MCV {result['model_mcv_fl']:.0f} fL"
                f"  (span {result['model_mcv_low_fl']:.0f}–{result['model_mcv_high_fl']:.0f})"
            )
        else:
            print(
                f"  MCV not pinned by these LEDs"
                f"  (pulses still allow {result['model_mcv_low_fl']:.0f}–{result['model_mcv_high_fl']:.0f} fL)"
            )
        extra = ""
        if "model_hct_pct" in result:
            extra += f"  hematocrit {result['model_hct_pct']:.1f}%"
        if "model_mch_pg" in result:
            extra += f"  MCH {result['model_mch_pg']:.1f} pg"
        print(
            f"  mold volume {result['mold_volume_fl']:.0f} fL"
            f"{extra}"
            f"  functional saturation {result['model_so2_pct']:.0f}%"
        )
        print(
            f"  mold area {result['mold_area_um2']:.0f} µm²"
            f"  mean chord {result['mold_chord_um']:.2f} µm"
            f"  cell optical density {result['mold_od_green_mod']:.1f},"
            f" {result['mold_od_red_mod']:.2f}, {result['mold_od_ir_mod']:.2f} mOD"
            f" at green, red, infrared"
        )
        print(f"  fit residual {result['model_fit_rms']:.3f}  green used {green}  single value pinned {trusted}")
        if "tree_anemia" in result:
            print(
                f"  tree anemia {result['tree_anemia']}"
                f"  severity {result['tree_severity']}"
                f"  size {result['tree_size']}"
                f"  Mentzer {result['tree_mentzer_low']:.1f}–{result['tree_mentzer_high']:.1f}"
                f" ({result['tree_mentzer_screen']})"
                f"  next {result['tree_next']}"
            )
        if result.get("lit_ratio_lesson"):
            print(f"  {result['lit_ratio_lesson']}")
            print(f"  published hemoglobin: {result['lit_hb_place']}")
            print(f"  published MCV: {result['lit_mcv_place']}")
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
