"""Features of a measured EMG voltage.

Time-domain definitions follow Phinyomark, Phukpattaranont, and Limsakul,
Expert Systems with Applications 2012, and Hudgins, Parker, and Scott,
IEEE TBME 1993. Frequency features are the mean, median, and peak of the
Welch spectrum. Wavelet energies use a Daubechies-4 bank. Autoregressive
coefficients are Yule–Walker. Sample entropy follows Richman and Moorman.
The Hurst exponent is rescaled range. Fractal dimension is Higuchi's.

Every number is computed from the samples passed in. A feature that the
window is too short or too flat to support is left out.
"""

from __future__ import annotations

import math

import numpy as np
import pywt
from scipy import signal

TD_KEYS = (
    "rms_mv",
    "iemg_mv",
    "mav_mv",
    "var_mv2",
    "wl_mv",
    "zc",
    "ssc",
    "wamp",
    "log_detector",
    "dasdv_mv",
)

FD_KEYS = (
    "mnf_hz",
    "mdf_hz",
    "pkf_hz",
    "ttp",
    "mnp",
)


def muscle_band(samples, fs):
    """20 Hz to 400 Hz, or to the Nyquist limit. The contraction lives in this band."""
    x = np.asarray(samples, dtype=float)
    finite = np.isfinite(x)
    if finite.sum() < 32:
        return None
    cleaned = x.copy()
    if not finite.all():
        cleaned[~finite] = np.median(cleaned[finite])
    if fs is None or fs < 80:
        return cleaned - np.median(cleaned)
    high = min(400.0, float(fs) * 0.45)
    if high <= 25.0:
        return cleaned - np.median(cleaned)
    sos = signal.butter(4, [20.0, high], btype="band", fs=float(fs), output="sos")
    return signal.sosfiltfilt(sos, cleaned)


def envelope(samples, fs):
    """Slow outline of the muscle band. For raw bipolar EMG a flex raises this line."""
    band = muscle_band(samples, fs)
    if band is None or fs is None or fs < 40:
        return None
    rectified = np.abs(band)
    cutoff = min(5.0, float(fs) * 0.2)
    sos = signal.butter(2, cutoff, btype="low", fs=float(fs), output="sos")
    return signal.sosfiltfilt(sos, rectified)


def board_envelope(samples, fs):
    """Slow SIG level for Muscle Sensor V3–style boards that already rectify.

    Those modules put contraction energy into a rising 0–Vs DC level, not into a
    20–400 Hz AC burst. A 5 Hz low-pass follows that level without the AC bandpass
    that would erase the flex.
    """
    x = np.asarray(samples, dtype=float)
    finite = np.isfinite(x)
    if finite.sum() < 32:
        return None
    cleaned = x.copy()
    if not finite.all():
        cleaned[~finite] = np.median(cleaned[finite])
    if fs is None or fs < 40:
        return cleaned
    cutoff = min(5.0, float(fs) * 0.2)
    sos = signal.butter(2, cutoff, btype="low", fs=float(fs), output="sos")
    return signal.sosfiltfilt(sos, cleaned)


def _ac(samples):
    x = np.asarray(samples, dtype=float)
    finite = np.isfinite(x)
    if finite.sum() < 16:
        return None
    if not finite.all():
        x = x.copy()
        x[~finite] = np.median(x[finite])
    return x - np.median(x)


def _threshold_mv(ac):
    """Noise gate from this window: one robust step of the measured voltage."""
    step = np.abs(np.diff(ac))
    if step.size == 0:
        return None
    scale = float(np.median(step))
    if scale <= 0:
        scale = float(np.std(ac))
    if scale <= 0:
        return None
    return scale


def time_domain(samples):
    ac = _ac(samples)
    if ac is None:
        return {}
    n = ac.size
    diff = np.diff(ac)
    thr = _threshold_mv(ac)
    rms = float(np.sqrt(np.mean(ac ** 2)))
    iemg = float(np.sum(np.abs(ac)))
    mav = float(np.mean(np.abs(ac)))
    var = float(np.sum(ac ** 2) / (n - 1))
    wl = float(np.sum(np.abs(diff)))
    dasdv = float(np.sqrt(np.sum(diff ** 2) / (n - 1)))
    out = {
        "rms_mv": rms,
        "iemg_mv": iemg,
        "mav_mv": mav,
        "var_mv2": var,
        "wl_mv": wl,
        "dasdv_mv": dasdv,
        "threshold_mv": None if thr is None else thr,
        "window_median_mv": float(np.median(np.asarray(samples, dtype=float)[np.isfinite(samples)])),
    }
    if thr is None:
        return out
    sign_change = (ac[:-1] * ac[1:] < 0) & (np.abs(diff) >= thr)
    out["zc"] = int(np.sum(sign_change))
    left = ac[1:-1] - ac[:-2]
    right = ac[1:-1] - ac[2:]
    out["ssc"] = int(np.sum((left * right > 0) & (np.abs(left) >= thr) & (np.abs(right) >= thr)))
    out["wamp"] = int(np.sum(np.abs(diff) >= thr))
    magnitude = np.maximum(np.abs(ac), 1e-3)
    out["log_detector"] = float(np.exp(np.mean(np.log(magnitude))))
    return out


def _spectrum(ac, fs, f_low=10.0):
    if ac is None or fs is None or fs <= 2 * f_low + 5 or ac.size < int(fs * 0.25):
        return None
    nperseg = min(ac.size, max(64, int(fs * 0.25)))
    freqs, power = signal.welch(ac, fs=fs, nperseg=nperseg, scaling="density")
    high = min(fs * 0.45, 450.0)
    keep = (freqs >= f_low) & (freqs <= high) & np.isfinite(power)
    if int(np.count_nonzero(keep)) < 4:
        return None
    freqs = freqs[keep]
    power = power[keep]
    if float(np.sum(power)) <= 0:
        return None
    return freqs, power


def frequency_domain(samples, fs):
    spec = _spectrum(_ac(samples), fs)
    if spec is None:
        return {}
    freqs, power = spec
    total = float(np.sum(power))
    mean_f = float(np.sum(freqs * power) / total)
    cumulative = np.cumsum(power)
    median_at = int(np.searchsorted(cumulative, 0.5 * cumulative[-1]))
    median_at = min(median_at, freqs.size - 1)
    peak_at = int(np.argmax(power))
    return {
        "mnf_hz": mean_f,
        "mdf_hz": float(freqs[median_at]),
        "pkf_hz": float(freqs[peak_at]),
        "ttp": total,
        "mnp": float(np.mean(power)),
        "band_low_hz": float(freqs[0]),
        "band_high_hz": float(freqs[-1]),
        "freqs_hz": freqs,
        "psd": power,
    }


def time_varying_median(samples, fs, win=128, hop=32):
    """Median frequency along the recording. Blank when the rate is too low."""
    ac = _ac(samples)
    if ac is None or fs is None or fs < 80 or ac.size < win:
        return None, None
    times = []
    values = []
    for start in range(0, ac.size - win + 1, hop):
        piece = frequency_domain(ac[start : start + win], fs)
        if "mdf_hz" not in piece:
            continue
        times.append((start + win / 2) / fs)
        values.append(piece["mdf_hz"])
    if len(times) < 2:
        return None, None
    return np.asarray(times), np.asarray(values)


def wavelet_energies(samples):
    ac = _ac(samples)
    if ac is None or ac.size < 32:
        return {}
    level = min(4, pywt.dwt_max_level(ac.size, "db4"))
    if level < 1:
        return {}
    coeffs = pywt.wavedec(ac, "db4", level=level)
    names = [f"dwt_a{level}"] + [f"dwt_d{level - i}" for i in range(level)]
    out = {}
    for name, coeff in zip(names, coeffs):
        out[name + "_energy"] = float(np.sum(np.asarray(coeff) ** 2))
    packet = pywt.WaveletPacket(ac, "db4", mode="symmetric", maxlevel=min(3, level))
    nodes = packet.get_level(packet.maxlevel, order="freq")
    for node in nodes:
        data = np.asarray(node.data, dtype=float)
        out["wpt_" + node.path + "_energy"] = float(np.sum(data ** 2))
    return out


def _yule_walker(ac, order):
    x = np.asarray(ac, dtype=float)
    n = x.size
    if n <= order + 8:
        return None
    corr = np.correlate(x, x, mode="full")
    r = corr[n - 1 : n + order] / n
    if r[0] <= 0:
        return None
    coef = np.zeros(order)
    error = float(r[0])
    for i in range(order):
        acc = float(r[i + 1])
        if i:
            acc += float(np.dot(coef[:i], r[i:0:-1]))
        reflection = -acc / error
        previous = coef[:i].copy()
        coef[i] = reflection
        if i:
            coef[:i] = previous + reflection * previous[::-1]
        error *= 1.0 - reflection * reflection
        if error <= 1e-12:
            return None
    return coef


def _cepstrum(coef):
    order = coef.size
    cep = np.zeros(order)
    cep[0] = -coef[0]
    for n in range(1, order):
        acc = float(coef[n])
        for m in range(n):
            acc += (1.0 - (m + 1) / (n + 1)) * float(coef[m]) * float(cep[n - 1 - m])
        cep[n] = -acc
    return cep


def autoregressive(samples):
    ac = _ac(samples)
    out = {}
    if ac is None:
        return out
    for order, name in ((4, "ar4"), (9, "ar9")):
        coef = _yule_walker(ac, order)
        if coef is None:
            continue
        for index, value in enumerate(coef, start=1):
            out[f"{name}_a{index}"] = float(value)
        if order == 4:
            for index, value in enumerate(_cepstrum(coef), start=1):
                out[f"cepstrum_c{index}"] = float(value)
    return out


def _phi(x, order, r, self_match):
    templates = x.size - order
    if templates < 2:
        return None
    blocks = np.lib.stride_tricks.sliding_window_view(x, order)
    total = 0.0
    counted = 0
    for i in range(blocks.shape[0]):
        dist = np.max(np.abs(blocks[i + (0 if self_match else 1) :] - blocks[i]), axis=1)
        if dist.size == 0:
            continue
        hits = float(np.sum(dist <= r))
        if self_match:
            hits += 1.0
            denom = blocks.shape[0]
            if hits <= 0:
                return None
            total += math.log(hits / denom)
            counted += 1
        else:
            total += hits
            counted += 1
    if counted == 0:
        return None
    if self_match:
        return total / counted
    return total


def sample_entropy(samples, m=2, r_scale=0.2):
    ac = _ac(samples)
    if ac is None or ac.size < m + 4:
        return None
    scale = float(np.std(ac))
    if scale <= 0:
        return None
    radius = r_scale * scale
    b = _phi(ac, m, radius, False)
    a = _phi(ac, m + 1, radius, False)
    if b is None or a is None or b <= 0 or a <= 0:
        return None
    return float(-math.log(a / b))


def approximate_entropy(samples, m=2, r_scale=0.2):
    ac = _ac(samples)
    if ac is None or ac.size < m + 4:
        return None
    scale = float(np.std(ac))
    if scale <= 0:
        return None
    radius = r_scale * scale
    phi_m = _phi(ac, m, radius, True)
    phi_n = _phi(ac, m + 1, radius, True)
    if phi_m is None or phi_n is None:
        return None
    return float(phi_m - phi_n)


def hurst_exponent(samples):
    ac = _ac(samples)
    if ac is None or ac.size < 64:
        return None
    sizes = []
    ratios = []
    length = 8
    while length <= ac.size // 2:
        parts = ac.size // length
        values = []
        for index in range(parts):
            seg = ac[index * length : (index + 1) * length]
            deviate = np.cumsum(seg - np.mean(seg))
            span = float(np.max(deviate) - np.min(deviate))
            spread = float(np.std(seg, ddof=1))
            if spread > 0 and span > 0:
                values.append(span / spread)
        if values:
            sizes.append(length)
            ratios.append(float(np.mean(values)))
        length *= 2
    if len(sizes) < 3:
        return None
    slope = np.polyfit(np.log(np.asarray(sizes, dtype=float)), np.log(np.asarray(ratios, dtype=float)), 1)[0]
    return float(slope)


def higuchi_fd(samples, k_max=8):
    ac = _ac(samples)
    if ac is None or ac.size < 32:
        return None
    n = ac.size
    k_max = min(k_max, n // 4)
    if k_max < 2:
        return None
    lengths = []
    ks = np.arange(1, k_max + 1)
    for k in ks:
        curve = []
        for m in range(k):
            idx = np.arange(m, n, k)
            if idx.size < 2:
                continue
            length = np.sum(np.abs(np.diff(ac[idx])))
            norm = (n - 1) / (k * (idx.size - 1))
            curve.append(length * norm)
        if not curve or min(curve) <= 0:
            return None
        lengths.append(float(np.mean(curve)))
    slope = np.polyfit(np.log(ks.astype(float)), np.log(np.asarray(lengths, dtype=float)), 1)[0]
    return float(-slope)


def nonlinear(samples):
    out = {}
    samp = sample_entropy(samples)
    apen = approximate_entropy(samples)
    hurst = hurst_exponent(samples)
    fractal = higuchi_fd(samples)
    if samp is not None:
        out["sampen"] = samp
    if apen is not None:
        out["apen"] = apen
    if hurst is not None:
        out["hurst"] = hurst
    if fractal is not None:
        out["higuchi_fd"] = fractal
    return out


def fatigue_slope(times_s, median_hz):
    """Hz per second of a measured median-frequency series. Blank below four points."""
    times_s = np.asarray(times_s, dtype=float)
    median_hz = np.asarray(median_hz, dtype=float)
    finite = np.isfinite(times_s) & np.isfinite(median_hz)
    if int(finite.sum()) < 4:
        return None
    times_s = times_s[finite]
    median_hz = median_hz[finite]
    if float(times_s[-1] - times_s[0]) <= 0:
        return None
    slope = np.polyfit(times_s, median_hz, 1)[0]
    return float(slope)


def extract(samples, fs):
    """All supported features of one measured window, taken from the muscle band."""
    band = muscle_band(samples, fs)
    result = {}
    if band is None:
        return result
    raw = np.asarray(samples, dtype=float)
    finite = raw[np.isfinite(raw)]
    result.update(time_domain(band))
    if finite.size:
        result["window_median_mv"] = float(np.median(finite))
    if float(np.std(band)) < 0.05:
        result["rms_mv"] = 0.0
        result["iemg_mv"] = 0.0
        result["mav_mv"] = 0.0
        result["var_mv2"] = 0.0
        result["wl_mv"] = 0.0
        result["dasdv_mv"] = 0.0
        for key in ("zc", "ssc", "wamp", "log_detector", "threshold_mv"):
            result.pop(key, None)
        result["fs_hz"] = None if fs is None else float(fs)
        result["n"] = int(raw.size)
        return result
    result.update({key: value for key, value in frequency_domain(band, fs).items() if key not in ("freqs_hz", "psd")})
    result.update(wavelet_energies(band))
    result.update(autoregressive(band))
    result.update(nonlinear(band))
    result["fs_hz"] = None if fs is None else float(fs)
    result["n"] = int(raw.size)
    return result


MEANINGS = {
    "sig_level_mv": (
        "SIG level",
        "mV",
        "Live Muscle Sensor envelope on GPIO6 (already rectified/smoothed by the board). Flex raises this DC level.",
    ),
    "rest_level_mv": (
        "Rest level",
        "mV",
        "Quiet baseline = lower envelope of recent SIG (about the 10th percentile). Updated while the arm is still.",
    ),
    "rise_mv": (
        "Rise above rest (Δ)",
        "mV",
        "SIG − rest. This is the contraction amplitude on an envelope sensor. FLEX when it clears the threshold.",
    ),
    "noise_mv": (
        "Noise floor",
        "mV",
        "Standard deviation of Δ while near rest. Measures electrode/ADC quietness.",
    ),
    "flex_thresh_mv": (
        "Flex threshold",
        "mV",
        "Δ needed to mark FLEX ≈ max(8 mV, 4× noise). Red dashed line on the Δ graph.",
    ),
    "ac_rms_mv": (
        "AC activation RMS",
        "mV",
        "RMS of the 20–400 Hz band of SIG. Extra burst energy on top of the envelope.",
    ),
    "onset_mv_s": (
        "Onset rate",
        "mV/s",
        "Positive d(SIG)/dt. Spikes when a contraction starts (the rising edge of the envelope).",
    ),
    "contraction_pct": (
        "Contraction %",
        "%",
        "Δ as a percent of the adaptive strong-flex target (grows with your peak Δ).",
    ),
    "flexing": ("Flexing", "", "True when Δ clears the flex threshold."),
    "window_s": ("Analysis window", "s", "Length of the sample block used for the feature formulas below."),
    "fs_hz": ("Sample rate", "Hz", "Measured samples per second from the ESP32 timestamps."),
    "n": ("Samples in window", "", "How many millivolt readings entered the formulas."),
    "rms_mv": (
        "RMS",
        "mV",
        "√(mean square) after removing the window median. Classic force-related EMG amplitude (Phinyomark).",
    ),
    "iemg_mv": (
        "IEMG",
        "mV",
        "Integrated EMG = sum of absolute amplitudes in the window. Total activation.",
    ),
    "mav_mv": (
        "MAV",
        "mV",
        "Mean absolute value. Average activation — common prosthetic control feature.",
    ),
    "var_mv2": (
        "Variance",
        "mV²",
        "Power of the zero-median window (sum of squares / (N−1)).",
    ),
    "wl_mv": (
        "Waveform length",
        "mV",
        "Sum of |x[i]−x[i−1]|. How much the waveform wiggles — complexity + amplitude.",
    ),
    "zc": (
        "Zero crossings",
        "",
        "Times the AC waveform crosses zero by more than the noise step. Related to frequency content.",
    ),
    "ssc": (
        "Slope sign changes",
        "",
        "Number of turns (slope sign flips) larger than the noise step. Frequency/complexity.",
    ),
    "wamp": (
        "Willison amplitude",
        "",
        "Count of steps |x[i]−x[i−1]| above the noise step. Fires more when the muscle is active.",
    ),
    "log_detector": (
        "Log detector",
        "mV",
        "exp(mean(log|x|)). Nonlinear force estimator (Hudgins / Phinyomark).",
    ),
    "dasdv_mv": (
        "DASDV",
        "mV",
        "Std. dev. of the first difference. Smoothness of the amplitude changes.",
    ),
    "mnf_hz": (
        "Mean frequency (MNF)",
        "Hz",
        "Power-weighted average frequency of the Welch spectrum. Falls with fatigue.",
    ),
    "mdf_hz": (
        "Median frequency (MDF)",
        "Hz",
        "Frequency that splits spectral power in half. Standard fatigue tracker.",
    ),
    "pkf_hz": (
        "Peak frequency",
        "Hz",
        "Frequency bin with the most power in this window.",
    ),
    "ttp": (
        "Total power",
        "mV²/Hz",
        "Sum of the power spectral density in the analyzed band.",
    ),
    "mnp": (
        "Mean power",
        "mV²/Hz",
        "Average PSD across that band.",
    ),
    "sampen": (
        "Sample entropy",
        "",
        "Irregularity (m=2, r=0.2·SD). Higher = less predictable firing.",
    ),
    "apen": (
        "Approximate entropy",
        "",
        "Irregularity including self-matches. Same m and r as sample entropy.",
    ),
    "hurst": (
        "Hurst exponent",
        "",
        "Rescaled-range slope. >0.5 = persistent trends in this window.",
    ),
    "higuchi_fd": (
        "Higuchi fractal dimension",
        "",
        "Geometric complexity across time scales (closer to 2 = more space-filling).",
    ),
}

# Feature display order with section headers for the live table.
FEATURE_SECTIONS = (
    (
        "A — Live envelope (this board’s SIG)",
        (
            "sig_level_mv",
            "rest_level_mv",
            "rise_mv",
            "noise_mv",
            "flex_thresh_mv",
            "onset_mv_s",
            "ac_rms_mv",
            "contraction_pct",
            "flexing",
            "fs_hz",
            "window_s",
            "n",
        ),
    ),
    (
        "B — Time-domain (Phinyomark / Hudgins)",
        (
            "rms_mv",
            "mav_mv",
            "iemg_mv",
            "var_mv2",
            "wl_mv",
            "zc",
            "ssc",
            "wamp",
            "log_detector",
            "dasdv_mv",
        ),
    ),
    (
        "C — Frequency-domain (Welch spectrum)",
        ("mnf_hz", "mdf_hz", "pkf_hz", "ttp", "mnp"),
    ),
    (
        "D — Nonlinear",
        ("sampen", "apen", "hurst", "higuchi_fd"),
    ),
)
