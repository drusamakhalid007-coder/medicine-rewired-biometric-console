"""Pulse-waveform features from a real PPG stream.

Definitions follow Kyriacou and Allen, Photoplethysmography (2022),
chapters 2, 4, 5, 7, 8 and 10, and the fiducial set used by pyPPG
(Charlton et al., Physiol Meas 2024): onset, systolic peak, dicrotic
notch, diastolic peak, crest time, reflection index, and delta-T.
The fingertip derivative waves follow Elgendi, Current Cardiology
Reviews: first derivative (VPG) and second derivative (APG) waves a–e,
with b/a, c/a, d/a, e/a and the aging index (b−c−d−e)/a. AC and DC
follow Allen, Physiological Measurement. The red–infrared ratio is the
contact optical quantity in Sun and Thakor, IEEE TBME. That paper's
camera imaging is not computed: this rig has no camera.
Chapter 4.4 and chapter 14 simulators are intentionally absent.
Blood pressure, cardiac output, and flow-mediated dilation are not
estimated: those protocols need a cuff or a calibration this rig does not have.
A wave that is not distinct is left blank.
"""

from __future__ import annotations

import numpy as np
import pywt
from scipy import signal

from ghost_mold import estimate_hemoglobin

# This ESP32-S3 build clocks the MAX30102 at 200 samples/s and averages 4, so the wire rate is about 50 lines/s.
NOMINAL_FS = 50.0


def _bandpass(x, fs, low=0.5, high=8.0):
    x = np.asarray(x, dtype=float)
    if x.size < int(fs * 3):
        return None
    high = min(high, fs * 0.45)
    sos = signal.butter(3, [low, high], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def _lowpass(x, fs, cutoff):
    x = np.asarray(x, dtype=float)
    if x.size < int(fs * 3):
        return None
    sos = signal.butter(2, cutoff, btype="lowpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


_DISPLAY_SOS = {}


def _wavelet_denoise(values):
    """Soft-threshold wavelet cleanup for a measured trace. Length is unchanged."""
    y = np.asarray(values, dtype=float)
    level = min(4, pywt.dwt_max_level(y.size, "sym4"))
    if level < 1:
        return y
    coeffs = pywt.wavedec(y, "sym4", level=level)
    sigma = float(np.median(np.abs(coeffs[-1])) / 0.6745)
    if sigma <= 0:
        return y
    thresh = sigma * np.sqrt(2.0 * np.log(y.size))
    cleaned = [coeffs[0]]
    cleaned.extend(pywt.threshold(c, thresh, mode="soft") for c in coeffs[1:])
    recovered = pywt.waverec(cleaned, "sym4")
    return recovered[: y.size]


def display_ac(values, fs=NOMINAL_FS):
    """Pulsatile part of a measured channel, for plotting only.

    Isolated spikes are replaced, then a symlet wavelet soft-threshold
    (the fingertip denoising family reviewed by Elgendi) removes the
    fine noise. The same 0.5–8 Hz Butterworth band used for fiducials
    follows. The saved recording is not changed.
    """
    y = np.asarray(values, dtype=float)
    finite = np.isfinite(y)
    if finite.sum() < int(fs * 2):
        return np.full(y.shape, np.nan)
    filled = y.copy()
    filled[~finite] = np.median(y[finite])
    local = signal.medfilt(filled, kernel_size=5)
    residual = filled - local
    mad = np.median(np.abs(residual - np.median(residual))) + 1e-9
    filled[np.abs(residual) > 8.0 * 1.4826 * mad] = local[np.abs(residual) > 8.0 * 1.4826 * mad]
    filled = _wavelet_denoise(filled)
    sos = _DISPLAY_SOS.get(fs)
    if sos is None:
        sos = signal.butter(3, [0.5, min(8.0, fs * 0.45)], btype="bandpass", fs=fs, output="sos")
        _DISPLAY_SOS[fs] = sos
    ac = signal.sosfilt(sos, filled - np.mean(filled))
    ac[: int(fs * 1.5)] = np.nan
    ac[~finite] = np.nan
    return ac


def _intervals(peaks, fs, period_s=None):
    if len(peaks) < 2:
        return np.array([])
    dt = np.diff(peaks) / fs
    dt = dt[(dt >= 0.30) & (dt <= 1.5)]
    if period_s is not None and period_s > 0:
        near = dt[(dt > 0.72 * period_s) & (dt < 1.35 * period_s)]
        if near.size >= 2:
            return near
    return dt


def red_ir_from_wire(first_word, second_word):
    """Map the two FIFO words onto 660 nm and 880 nm for this module.

    The first word on the wire carries the larger pulsatile swing. At a high
    saturation that is the infrared LED, not the red one. A reference
    oximeter reading near 98% matches Maxim's curve only when the second word
    is treated as red.
    """
    return second_word, first_word


def _sine_amplitude(values, fs, freq_hz):
    values = np.asarray(values, dtype=float)
    count = values.size
    if count < 8 or freq_hz <= 0:
        return 0.0
    times = np.arange(count) / fs
    window = np.hanning(count)
    coeff = np.sum((values - np.mean(values)) * window * np.exp(-2j * np.pi * freq_hz * times))
    return float(2.0 * abs(coeff) / (np.sum(window) + 1e-12))


def cardiac_frequency_hz(values, fs):
    """Heart-rate frequency from the pulsatile swing, in hertz.

    A slow wander can dominate the autocorrelation and report half the rate.
    The rate used here is the peak of the differentiated signal between 45 and
    190 beats per minute, and only when that peak stands above its neighbours
    and the swing is large enough to be a pulse.
    """
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    if finite.sum() < int(fs * 6):
        return None
    cleaned = values.copy()
    cleaned[~finite] = np.median(values[finite])
    centered = cleaned - np.mean(cleaned)
    if float(np.std(centered)) < 1e-6:
        return None
    nperseg = min(centered.size, max(int(fs * 4), int(fs * 8)))
    if nperseg < int(fs * 4):
        return None
    freqs, power = signal.welch(centered, fs=fs, nperseg=nperseg)
    band = (freqs >= 0.75) & (freqs <= 3.2)
    if int(np.count_nonzero(band)) < 5:
        return None
    chosen_power = power[band]
    chosen_freq = freqs[band]
    kernel = 7 if chosen_power.size >= 7 else (chosen_power.size // 2 * 2 + 1)
    floor = signal.medfilt(chosen_power, kernel_size=max(kernel, 1))
    score = chosen_power / (floor + 1e-18)
    index = int(np.argmax(score))
    if float(score[index]) < 4.0:
        return None
    freq = float(chosen_freq[index])
    half = freq / 2.0
    if half >= float(chosen_freq[0]):
        half_index = int(np.argmin(np.abs(chosen_freq - half)))
        # A sharp pulse has a strong second hump. The derivative used to lock onto
        # that hump and report about twice the heart rate. Keep the lower rate
        # when it carries a real share of the power.
        if float(chosen_power[half_index]) >= 0.35 * float(chosen_power[index]):
            freq = float(chosen_freq[half_index])
            index = half_index
    if 0 < index < chosen_power.size - 1:
        left, mid, right = (float(chosen_power[index - 1]), float(chosen_power[index]), float(chosen_power[index + 1]))
        denom = left - 2.0 * mid + right
        if denom != 0:
            shift = 0.5 * (left - right) / denom
            shift = max(-0.5, min(0.5, shift))
            step = float(chosen_freq[1] - chosen_freq[0]) if chosen_freq.size > 1 else 0.0
            freq = freq + shift * step
    half_amp = _sine_amplitude(cleaned, fs, freq / 2.0) if freq / 2.0 >= 0.75 else 0.0
    amplitude = _sine_amplitude(cleaned, fs, freq)
    if half_amp > amplitude:
        freq = freq / 2.0
        amplitude = half_amp
    level = float(np.median(np.abs(cleaned)))
    floor_amp = 20.0 if level > 5000.0 else 8.0
    if amplitude < floor_amp:
        return None
    return freq


def spo2_from_ratio(ratio):
    """Maxim's MAX30102 quadratic, percent. Blank outside the curve's working range."""
    if ratio is None or not np.isfinite(ratio):
        return None
    if not 0.30 <= float(ratio) <= 1.50:
        return None
    value = -45.060 * ratio * ratio + 30.354 * ratio + 94.845
    if not 70.0 <= value <= 100.0:
        return None
    return float(value)


def perfusion_spo2(red, ir, fs):
    """SpO2 from the red and infrared swings at the measured heart rate."""
    ir = np.asarray(ir, dtype=float)
    red = np.asarray(red, dtype=float)
    if red.size != ir.size or red.size < int(fs * 6):
        return None, None
    if float(np.median(ir)) < 15000 or float(np.median(red)) < 15000:
        return None, None
    freq = cardiac_frequency_hz(ir, fs)
    if freq is None:
        freq = cardiac_frequency_hz(red, fs)
    if freq is None:
        return None, None
    red_amp = _sine_amplitude(red, fs, freq)
    ir_amp = _sine_amplitude(ir, fs, freq)
    if ir_amp < 20.0 or red_amp < 10.0:
        return None, None
    ratio = (red_amp / abs(float(np.median(red)))) / (ir_amp / abs(float(np.median(ir))))
    return spo2_from_ratio(ratio), ratio


def _pulse_period_samples(filtered, fs):
    """Samples in one repeating pulse. The lag is the strongest match between about 35 and 180 per minute."""
    values = np.asarray(filtered, dtype=float)
    if values.size < int(fs * 4):
        return None
    centered = values - np.mean(values)
    scale = float(np.std(centered))
    if scale < 1e-9:
        return None
    centered = centered / scale
    acf = np.correlate(centered, centered, mode="full")
    acf = acf[centered.size - 1 :]
    acf = acf / (acf[0] + 1e-12)
    lo = max(1, int(round(0.33 * fs)))
    hi = int(round(min(1.7 * fs, acf.size - 1)))
    if hi <= lo + 2:
        return None
    found, _ = signal.find_peaks(acf[lo:hi], distance=max(1, lo // 2))
    if found.size == 0:
        lag = lo + int(np.argmax(acf[lo:hi]))
        return int(lag) if acf[lag] >= 0.2 else None
    found = found + lo
    lag = int(max(found, key=lambda index: acf[index]))
    return lag if acf[lag] >= 0.2 else None


def _peak_distance(filtered, fs):
    freq = None if filtered is None else cardiac_frequency_hz(filtered, fs)
    if freq is not None:
        return max(1, int(round(0.58 / freq * fs))), 1.0 / freq
    period = None if filtered is None else _pulse_period_samples(filtered, fs)
    if period is None:
        return max(1, int(round(0.33 * fs))), None
    # A lag at twice the pulse still has a strong half-lag when the beats are real.
    half = period // 2
    lo = max(1, int(round(0.33 * fs)))
    if half >= lo:
        values = np.asarray(filtered, dtype=float)
        centered = values - np.mean(values)
        scale = float(np.std(centered))
        if scale > 1e-9:
            centered = centered / scale
            acf = np.correlate(centered, centered, mode="full")
            acf = acf[centered.size - 1 :]
            acf = acf / (acf[0] + 1e-12)
            if half < acf.size and acf[half] >= 0.75 * acf[min(period, acf.size - 1)]:
                period = half
    return max(int(round(0.30 * fs)), int(round(0.55 * period))), period / fs


def _systolic_peaks(filtered, fs):
    if filtered is None or filtered.size < int(fs * 2):
        empty = np.array([], dtype=int)
        return empty, None, np.asarray([] if filtered is None else filtered, dtype=float)
    distance, period_s = _peak_distance(filtered, fs)
    wave = np.asarray(filtered, dtype=float)
    prom = max(float(np.std(wave)) * 0.35, 1e-9)
    upright, _ = signal.find_peaks(wave, distance=distance, prominence=prom)
    inverted, _ = signal.find_peaks(-wave, distance=distance, prominence=prom)

    def mismatch(peaks):
        if len(peaks) < 3:
            return 1e9
        gap = float(np.median(np.diff(peaks)) / fs)
        if period_s is None:
            return -len(peaks)
        return abs(gap - period_s)

    if mismatch(inverted) + 0.015 < mismatch(upright):
        return inverted, period_s, -wave
    return upright, period_s, wave


def _local_extreme(values, start, kind, min_swing):
    """First local max or min after start whose swing clears min_swing."""
    for i in range(start + 1, values.size - 1):
        if kind == "max" and values[i - 1] <= values[i] > values[i + 1]:
            if values[i] - values[start] >= min_swing:
                return i
        if kind == "min" and values[i - 1] >= values[i] < values[i + 1]:
            if values[start] - values[i] >= min_swing:
                return i
    return None


def _derivative_waves(beat, peak):
    """VPG and APG on one beat. c, d, and e stay None when they are not distinct."""
    n = beat.size
    window = 9 if n > 9 else n - (1 - n % 2)
    if window >= 5 and window < n:
        smooth = signal.savgol_filter(beat, window_length=window, polyorder=2)
    else:
        smooth = beat
    vpg = np.gradient(smooth)
    apg = np.gradient(vpg)
    u = int(np.argmax(vpg[: peak + 1]))
    a = int(np.argmax(apg[: peak + 1]))
    b = c = d = e = None
    scale = abs(float(apg[a])) + 1e-12
    if a < peak and apg[a] > 0:
        b_end = min(n - 1, max(peak, a + 1) + 3)
        b_at = int(a + np.argmin(apg[a:b_end]))
        if b_at > a and apg[b_at] < 0 and apg[a] - apg[b_at] >= 0.2 * scale:
            b = b_at
    if b is not None:
        c = _local_extreme(apg, b, "max", 0.12 * scale)
    if c is not None:
        d = _local_extreme(apg, c, "min", 0.12 * scale)
    if d is not None:
        e = _local_extreme(apg, d, "max", 0.12 * scale)
    f = _local_extreme(apg, e, "min", 0.12 * scale) if e is not None else None
    return {
        "u": u,
        "a": a,
        "b": b,
        "c": c,
        "d": d,
        "e": e,
        "f": f,
        "vpg": vpg,
        "apg": apg,
        "second_a": float(apg[a]),
        "second_b": None if b is None else float(apg[b]),
        "second_c": None if c is None else float(apg[c]),
        "second_d": None if d is None else float(apg[d]),
        "second_e": None if e is None else float(apg[e]),
        "second_f": None if f is None else float(apg[f]),
    }


def _beat_fiducials(beat, fs):
    """Fiducials on one foot-aligned beat. Missing points stay None."""
    beat = np.asarray(beat, dtype=float)
    n = beat.size
    if n < int(0.35 * fs):
        return None
    baseline = float(beat[0])
    peak = int(np.argmax(beat))
    amp = float(beat[peak] - baseline)
    if amp <= 0 or peak < 2 or peak > n - 3:
        return None

    deriv = np.gradient(beat)
    waves = _derivative_waves(beat, peak)

    notch = None
    diastolic = None
    for i in range(peak + 2, n - 2):
        if deriv[i - 1] < 0 <= deriv[i] and beat[i] < beat[peak] - 0.05 * amp:
            notch = i
            break
    if notch is not None and notch < n - 3:
        tail = beat[notch:]
        dia = notch + int(np.argmax(tail))
        if beat[dia] > beat[notch] + 0.02 * amp and dia > notch:
            diastolic = dia
        else:
            notch = None

    half = baseline + 0.5 * amp
    above = np.flatnonzero(beat >= half)
    width50 = (above[-1] - above[0]) / fs if above.size > 1 else None
    upper = baseline + 0.75 * amp
    above75 = np.flatnonzero(beat >= upper)
    width75 = (above75[-1] - above75[0]) / fs if above75.size > 1 else None

    end_sys = notch if notch is not None else peak
    area_sys = float(np.trapezoid(np.maximum(beat[: end_sys + 1] - baseline, 0), dx=1 / fs))
    area_dia = None
    if notch is not None:
        area_dia = float(np.trapezoid(np.maximum(beat[notch:] - baseline, 0), dx=1 / fs))

    sys_amp = amp
    dia_amp = float(beat[diastolic] - baseline) if diastolic is not None else None
    return {
        "peak": peak,
        "notch": notch,
        "diastolic": diastolic,
        "u": waves["u"],
        "a": waves["a"],
        "b": waves["b"],
        "c": waves["c"],
        "d": waves["d"],
        "e": waves["e"],
        "f": waves["f"],
        "vpg": waves["vpg"],
        "apg": waves["apg"],
        "crest_s": peak / fs,
        "width50_s": width50,
        "width75_s": width75,
        "sys_time_s": (notch / fs) if notch is not None else None,
        "dia_time_s": ((n - 1 - notch) / fs) if notch is not None else None,
        "delta_t_s": ((diastolic - peak) / fs) if diastolic is not None else None,
        "sys_amp": sys_amp,
        "dia_amp": dia_amp,
        "area_sys": area_sys,
        "area_dia": area_dia,
        "second_a": waves["second_a"],
        "second_b": waves["second_b"],
        "second_c": waves["second_c"],
        "second_d": waves["second_d"],
        "second_e": waves["second_e"],
        "second_f": waves["second_f"],
        "beat": beat,
        "deriv": deriv,
    }


def _segment_beats(filtered, fs):
    peaks, period_s, wave = _systolic_peaks(filtered, fs)
    beats = []
    for i, peak in enumerate(peaks):
        left = int(peaks[i - 1]) if i else max(0, int(peak - 0.7 * fs))
        foot = left + int(np.argmin(wave[left : peak + 1]))
        if i + 1 < len(peaks):
            right = int(peaks[i + 1])
            next_foot = peak + int(np.argmin(wave[peak : right + 1]))
        else:
            continue
        if not (int(0.35 * fs) <= next_foot - foot <= int(1.5 * fs)):
            continue
        fid = _beat_fiducials(wave[foot:next_foot], fs)
        if fid is None:
            continue
        fid["foot_index"] = int(foot)
        fid["peak_index"] = int(foot + fid["peak"])
        beats.append(fid)
    return beats, peaks, period_s, wave


def _acceptable_beat(beat, fs):
    """One beat of this recording. The peak has to fall before the last part of the beat."""
    pwd = (len(beat["beat"]) - 1) / fs
    crest = float(beat["crest_s"])
    return 0.40 <= pwd <= 1.50 and 0.06 <= crest <= 0.90 and crest <= 0.72 * pwd


def _periodicity(filtered, fs):
    peaks, period_s, _wave = _systolic_peaks(filtered, fs)
    intervals = _intervals(peaks, fs, period_s)
    if intervals.size < 3:
        return 0.0
    cv = float(np.std(intervals) / np.mean(intervals))
    if cv > 0.25:
        return 0.0
    return float(intervals.size) * (1.0 - cv) * float(np.std(filtered))


def _ensemble(samples, feet, length):
    chunks = []
    for foot in feet:
        stop = foot + length
        if foot < 0 or stop > samples.size:
            continue
        piece = samples[foot:stop].astype(float)
        chunks.append(piece - piece[0])
    if len(chunks) < 4:
        return None, 0
    return np.mean(chunks, axis=0), len(chunks)


def _band_power(values, fs, low, high):
    values = np.asarray(values, dtype=float)
    values = values - np.mean(values)
    if values.size < 16 or np.std(values) < 1e-9:
        return None
    nperseg = min(values.size, max(16, int(fs * 8)))
    freqs, power = signal.welch(values, fs=fs, nperseg=nperseg)
    chosen = (freqs >= low) & (freqs < high)
    if not np.any(chosen):
        return None
    return float(np.trapezoid(power[chosen], freqs[chosen]))


def _clear_rate(values, duration_s):
    """Breaths per minute when a respiratory peak is distinct. Otherwise None."""
    values = np.asarray(values, dtype=float)
    if values.size < 8 or duration_s < 12:
        return None
    rate = (values.size - 1) / duration_s
    if rate <= 0.5:
        return None
    centered = values - np.mean(values)
    if np.std(centered) < 1e-9:
        return None
    nperseg = min(values.size, max(8, values.size // 2 * 2))
    freqs, power = signal.welch(centered, fs=rate, nperseg=nperseg)
    band = (freqs >= 0.15) & (freqs <= 0.45)
    if not np.any(band):
        return None
    local = power[band]
    peak = int(np.argmax(local))
    if local[peak] < 4.0 * float(np.median(local) + 1e-12):
        return None
    return float(freqs[band][peak] * 60.0)


def _sqi(filtered, beats, fs):
    """Quality of the measured window. A failing index withholds the pulse clip."""
    beat = np.asarray(beats[-1]["beat"], dtype=float)
    centered = beat - np.mean(beat)
    std = float(np.std(centered))
    if std < 1e-9:
        return {}
    skew = float(np.mean(centered**3) / std**3)
    kurtosis = float(np.mean(centered**4) / std**4 - 3.0)
    wide = _band_power(filtered, fs, 0.5, 8.0)
    cardiac = _band_power(filtered, fs, 0.7, 3.5)
    band = None if wide is None or cardiac is None or wide <= 0 else cardiac / wide
    template = None
    if len(beats) >= 4:
        length = min(len(item["beat"]) for item in beats[-4:])
        chunks = [np.asarray(item["beat"][:length], dtype=float) - item["beat"][0] for item in beats[-4:]]
        mean = np.mean(chunks, axis=0)
        last = chunks[-1]
        if np.std(mean) > 0 and np.std(last) > 0:
            template = float(np.corrcoef(last, mean)[0, 1])
    recent = beats[-6:]
    shape_ok = sum(1 for item in recent if _acceptable_beat(item, fs)) >= 3
    passed = (
        shape_ok
        and skew > -0.25
        and (band is None or band >= 0.35)
        and (template is None or template >= 0.4)
    )
    quality = {"sqi_skew": skew, "sqi_kurtosis": kurtosis, "sqi_pass": passed}
    if band is not None:
        quality["sqi_band"] = band
    if template is not None:
        quality["sqi_template"] = template
    return quality


def prv_bands(intervals_s):
    """LF and HF of a pulse-interval series. Blank until two minutes are on the record."""
    intervals_s = np.asarray(intervals_s, dtype=float)
    if intervals_s.size < 40 or float(np.sum(intervals_s)) < 120.0:
        return {}
    times = np.cumsum(intervals_s)
    times = times - times[0]
    grid = np.arange(0.0, times[-1], 0.25)
    if grid.size < 128:
        return {}
    series = np.interp(grid, times, intervals_s)
    series = series - np.mean(series)
    freqs, power = signal.welch(series, fs=4.0, nperseg=min(grid.size, 256))
    def band(low, high):
        chosen = (freqs >= low) & (freqs < high)
        if not np.any(chosen):
            return None
        return float(np.trapezoid(power[chosen], freqs[chosen]))
    lf = band(0.04, 0.15)
    hf = band(0.15, 0.40)
    if lf is None or hf is None or hf <= 0:
        return {}
    return {"prv_lf_ms2": lf * 1e6, "prv_hf_ms2": hf * 1e6, "prv_lfhf": lf / hf}


def _morph_ensemble(beats):
    """Mean and spread of foot-aligned measured beats. Blank below four beats."""
    if len(beats) < 4:
        return None, None, 0
    length = int(np.median([len(item["beat"]) for item in beats]))
    if length < 8:
        return None, None, 0
    chunks = []
    target = np.linspace(0.0, 1.0, length)
    for item in beats:
        beat = np.asarray(item["beat"], dtype=float)
        if beat.size < 8:
            continue
        source = np.linspace(0.0, 1.0, beat.size)
        chunks.append(np.interp(target, source, beat - beat[0]))
    if len(chunks) < 4:
        return None, None, 0
    stack = np.vstack(chunks)
    return stack.mean(axis=0), stack.std(axis=0), len(chunks)


def spar_projection(values, tau):
    """Symmetric projection of one measured trace. Delay is one third of its period."""
    values = np.asarray(values, dtype=float)
    tau = int(tau)
    if tau < 2 or values.size < 3 * tau + 8:
        return None
    first = values[: values.size - 2 * tau]
    second = values[tau : values.size - tau]
    third = values[2 * tau :]
    count = min(first.size, second.size, third.size)
    first, second, third = first[:count], second[:count], third[:count]
    finite = np.isfinite(first) & np.isfinite(second) & np.isfinite(third)
    if int(finite.sum()) < 40:
        return None
    first, second, third = first[finite], second[finite], third[finite]
    along = (2.0 * first - second - third) / np.sqrt(6.0)
    across = (second - third) / np.sqrt(2.0)
    return along, across


def _perfusion(raw, filtered):
    raw = np.asarray(raw, dtype=float)
    if filtered is None or raw.size == 0:
        return None, None
    dc = float(np.median(raw))
    if abs(dc) < 1e-6:
        return None, None
    ac = float(np.sqrt(np.mean(filtered**2)))
    return ac / abs(dc) * 100.0, dc


def _optical_ratio(red_pi_ac, red_dc, ir_pi_ac, ir_dc):
    if None in (red_pi_ac, red_dc, ir_pi_ac, ir_dc):
        return None
    if abs(red_dc) < 1 or abs(ir_dc) < 1 or ir_pi_ac <= 0:
        return None
    return (red_pi_ac / abs(red_dc)) / (ir_pi_ac / abs(ir_dc))


def _respiratory_rate(raw, fs):
    baseline = _lowpass(raw, fs, 0.5)
    if baseline is None:
        return None
    baseline = baseline - np.mean(baseline)
    if np.std(baseline) < 1e-6:
        return None
    freqs, power = signal.welch(baseline, fs=fs, nperseg=min(len(baseline), int(fs * 8)))
    band = (freqs >= 0.15) & (freqs <= 0.45)
    if not np.any(band):
        return None
    local = power[band]
    k = int(np.argmax(local))
    if local[k] < 4.0 * float(np.median(local) + 1e-12):
        return None
    return float(freqs[band][k] * 60.0)


def _lag_ms(a, b, fs, max_ms=300):
    if a is None or b is None:
        return None
    n = min(a.size, b.size)
    a = a[-n:] - np.mean(a[-n:])
    b = b[-n:] - np.mean(b[-n:])
    if np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return None
    corr = signal.correlate(a, b, mode="full")
    lags = signal.correlation_lags(n, n, mode="full")
    limit = int(max_ms / 1000 * fs)
    keep = np.abs(lags) <= limit
    if not np.any(keep):
        return None
    corr = corr[keep]
    lags = lags[keep]
    best = int(np.argmax(corr))
    scale = np.std(a) * np.std(b) * n
    if corr[best] / scale < 0.3:
        return None
    return float(-lags[best] / fs * 1000.0)


def analyze(green, red, ir, fs=NOMINAL_FS):
    """Return raw views, the latest real beats, and features. No filled-in values."""
    green = np.asarray(green, dtype=float)
    red = np.asarray(red, dtype=float) if red is not None else np.array([])
    ir = np.asarray(ir, dtype=float) if ir is not None else np.array([])
    result = {
        "fs": fs,
        "waiting": green.size < int(fs * 3),
        "features": {},
        "beats": [],
        "channel": None,
        "filtered": None,
        "filtered_green": None,
        "filtered_red": None,
        "filtered_ir": None,
        "ensemble_red": None,
        "ensemble_ir": None,
        "ensemble_red_n": 0,
        "ensemble_ir_n": 0,
        "green_beats": [],
    }
    if result["waiting"]:
        return result

    fg = _bandpass(green, fs)
    fr = _bandpass(red, fs) if red.size == green.size else None
    fi = _bandpass(ir, fs) if ir.size == green.size else None
    result["filtered_green"] = fg
    result["filtered_red"] = fr
    result["filtered_ir"] = fi

    covered = (
        red.size == green.size
        and ir.size == green.size
        and float(np.nanmedian(red)) >= 15000
        and float(np.nanmedian(ir)) >= 15000
    )
    if not covered:
        return result

    candidates = []
    if fg is not None and np.std(fg) > 1e-6:
        candidates.append(("green", green, fg))
    if fi is not None and np.median(ir) > 10000:
        candidates.append(("infrared", ir, fi))
    if fr is not None and np.median(red) > 10000:
        candidates.append(("red", red, fr))
    if not candidates:
        return result

    prepared = []
    for item_name, item_raw, item_filtered in candidates:
        item_beats, item_peaks, item_period, item_wave = _segment_beats(item_filtered, fs)
        good = sum(1 for beat in item_beats[-6:] if _acceptable_beat(beat, fs))
        prepared.append((good, _periodicity(item_filtered, fs), item_name, item_raw, item_wave, item_beats, item_peaks, item_period))
    covered = [item for item in prepared if item[2] in ("red", "infrared") and item[0] >= 3]
    usable = covered or [item for item in prepared if item[0] >= 3]
    chosen = max(usable or prepared, key=lambda item: (item[0], item[1]))
    _good, _score, name, raw, filtered, beats, peaks, period_s = chosen
    result["channel"] = name
    result["filtered"] = filtered
    result["beats"] = beats[-8:]
    result["peaks"] = peaks

    intervals = _intervals(peaks, fs, period_s)
    features = {}
    if intervals.size:
        features["hr_bpm"] = 60.0 / float(np.median(intervals))
        features["ibi_ms"] = float(np.median(intervals) * 1000.0)
        if intervals.size >= 6:
            features["sdnn_ms"] = float(np.std(intervals, ddof=1) * 1000.0)
            diff_ms = np.diff(intervals) * 1000.0
            features["rmssd_ms"] = float(np.sqrt(np.mean(diff_ms**2)))
            features["pnn50_pct"] = float(np.mean(np.abs(diff_ms) > 50.0) * 100.0)
            successive = np.diff(intervals)
            features["sdsd_ms"] = float(np.std(successive, ddof=1) * 1000.0)
            sd1 = float(np.sqrt(np.var(successive, ddof=1) / 2.0))
            sd2_sq = 2.0 * float(np.var(intervals, ddof=1)) - sd1 ** 2
            if sd1 > 0 and sd2_sq > 0:
                features["sd1_ms"] = sd1 * 1000.0
                features["sd2_ms"] = float(np.sqrt(sd2_sq) * 1000.0)
                features["sd1_sd2"] = features["sd1_ms"] / features["sd2_ms"]

    if beats:
        last = beats[-1]
        features["crest_ms"] = last["crest_s"] * 1000.0
        if last["width50_s"] is not None:
            features["width50_ms"] = last["width50_s"] * 1000.0
        if last["sys_time_s"] is not None:
            features["tsys_ms"] = last["sys_time_s"] * 1000.0
        if last["dia_time_s"] is not None:
            features["tdia_ms"] = last["dia_time_s"] * 1000.0
        if last["delta_t_s"] is not None:
            features["delta_t_ms"] = last["delta_t_s"] * 1000.0
        if last["dia_amp"] is not None and last["sys_amp"]:
            features["reflection_index_pct"] = last["dia_amp"] / last["sys_amp"] * 100.0
            features["augmentation_index_pct"] = (last["sys_amp"] - last["dia_amp"]) / last["sys_amp"] * 100.0
        if last["area_dia"] is not None and last["area_sys"] > 0:
            features["ipa"] = last["area_dia"] / last["area_sys"]
        amp_a = last["second_a"]
        if abs(amp_a) > 1e-9:
            if last["second_b"] is not None:
                features["b_over_a"] = last["second_b"] / amp_a
            if last["second_c"] is not None:
                features["c_over_a"] = last["second_c"] / amp_a
            if last["second_d"] is not None:
                features["d_over_a"] = last["second_d"] / amp_a
            if last["second_e"] is not None:
                features["e_over_a"] = last["second_e"] / amp_a
            if last["second_f"] is not None:
                features["f_over_a"] = last["second_f"] / amp_a
            if None not in (last["second_b"], last["second_c"], last["second_d"], last["second_e"]):
                features["aging_index"] = (
                    last["second_b"] - last["second_c"] - last["second_d"] - last["second_e"]
                ) / amp_a
        features["vpg_ms"] = last["u"] / fs * 1000.0
        features["vpg_amp"] = float(last["vpg"][last["u"]])
        if last["b"] is not None and last["d"] is not None and last["d"] > last["b"]:
            features["apg_slope_bd"] = (last["second_d"] - last["second_b"]) / ((last["d"] - last["b"]) / fs)
        features["pwd_ms"] = (len(last["beat"]) - 1) / fs * 1000.0
        features["pulse_amp"] = last["sys_amp"]
        if last["width75_s"] is not None:
            features["width75_ms"] = last["width75_s"] * 1000.0
        if features.get("crest_ms") and features["pwd_ms"] > 0:
            features["upstroke_fraction"] = features["crest_ms"] / features["pwd_ms"]
        if last["crest_s"] > 0:
            features["mean_upstroke"] = last["sys_amp"] / last["crest_s"]
        if features.get("tdia_ms") and features["pwd_ms"] > 0:
            features["diastole_fraction"] = features["tdia_ms"] / features["pwd_ms"]
        if last["notch"] is not None and last["sys_amp"] > 0:
            notch_height = float(last["beat"][last["notch"]] - last["beat"][0])
            features["notch_height_pct"] = notch_height / last["sys_amp"] * 100.0
        for wave, name in (
            ("a", "a_ms"),
            ("b", "b_ms"),
            ("c", "c_ms"),
            ("d", "d_ms"),
            ("e", "e_ms"),
            ("f", "f_ms"),
        ):
            if last[wave] is not None:
                features[name] = last[wave] / fs * 1000.0
        if last["a"] is not None and last["b"] is not None and last["b"] > last["a"]:
            features["ab_ms"] = (last["b"] - last["a"]) / fs * 1000.0
        features["area_sys"] = last["area_sys"]
        if last["area_dia"] is not None:
            features["area_dia"] = last["area_dia"]
            features["area_total"] = last["area_sys"] + last["area_dia"]
            if features["area_total"] > 0:
                features["systolic_area_pct"] = last["area_sys"] / features["area_total"] * 100.0
        features["notch_seen"] = last["notch"] is not None
        features.update(_sqi(filtered, beats, fs))
        if len(beats) >= 8:
            amps = [item["sys_amp"] for item in beats]
            span = (beats[-1]["foot_index"] - beats[0]["foot_index"]) / fs
            riav = _clear_rate(amps, span)
            if riav is not None:
                features["riav_per_min"] = riav
        if intervals.size >= 8:
            rifv = _clear_rate(intervals, float(np.sum(intervals)))
            if rifv is not None:
                features["rifv_per_min"] = rifv

    pi_g, dc_g = _perfusion(green, fg)
    pi_r, dc_r = _perfusion(red, fr) if fr is not None else (None, None)
    pi_i, dc_i = _perfusion(ir, fi) if fi is not None else (None, None)
    if pi_g is not None:
        features["pi_green_pct"] = pi_g
    if pi_r is not None:
        features["pi_red_pct"] = pi_r
    if pi_i is not None:
        features["pi_ir_pct"] = pi_i
    if dc_g is not None:
        features["dc_green"] = dc_g
    if dc_r is not None:
        features["dc_red"] = dc_r
    if dc_i is not None:
        features["dc_ir"] = dc_i

    red_cardiac = _bandpass(red, fs, 0.7, 3.5) if red.size == green.size else None
    ir_cardiac = _bandpass(ir, fs, 0.7, 3.5) if ir.size == green.size else None
    red_ac = float(np.sqrt(np.mean(red_cardiac**2))) if red_cardiac is not None else None
    ir_ac = float(np.sqrt(np.mean(ir_cardiac**2))) if ir_cardiac is not None else None
    if red_cardiac is not None and ir_cardiac is not None:
        if np.std(red_cardiac) > 0 and np.std(ir_cardiac) > 0:
            features["red_ir_corr"] = float(np.corrcoef(red_cardiac, ir_cardiac)[0, 1])
    ratio = _optical_ratio(red_ac, dc_r, ir_ac, dc_i)
    if ratio is not None and dc_i is not None and dc_i > 30000:
        features["ratio_R"] = ratio
    spo2, cardiac_ratio = perfusion_spo2(red, ir, fs)
    if cardiac_ratio is not None:
        features["ratio_R"] = float(cardiac_ratio)
    if spo2 is not None:
        features["spo2_pct"] = float(spo2)

    breath = _respiratory_rate(raw, fs)
    if breath is not None:
        features["resp_per_min"] = breath

    pis = []
    for beat in beats:
        dc = float(np.median(raw))
        if abs(dc) > 1e-6:
            pis.append(beat["sys_amp"] / abs(dc) * 100.0)
    if len(pis) >= 4 and max(pis) > 0 and intervals.size >= 4:
        if float(np.std(intervals) / np.mean(intervals)) < 0.2:
            features["pvi_pct"] = (max(pis) - min(pis)) / max(pis) * 100.0

    green_feet = []
    if fg is not None:
        green_beats, _, _, _ = _segment_beats(fg, fs)
        result["green_beats"] = green_beats[-8:]
        green_feet = [beat["foot_index"] for beat in green_beats]
    beat_len = int(np.median(intervals) * fs) if intervals.size else int(0.8 * fs)
    if fr is not None and green_feet:
        ensemble_red, n_red = _ensemble(fr, green_feet, beat_len)
        result["ensemble_red"] = ensemble_red
        result["ensemble_red_n"] = n_red
    if fi is not None and green_feet:
        ensemble_ir, n_ir = _ensemble(fi, green_feet, beat_len)
        result["ensemble_ir"] = ensemble_ir
        result["ensemble_ir_n"] = n_ir

    morph_mean, morph_sd, morph_n = _morph_ensemble(beats)
    result["ensemble_morph"] = morph_mean
    result["ensemble_morph_sd"] = morph_sd
    result["ensemble_morph_n"] = morph_n
    if intervals.size and len(beats) >= 4 and filtered is not None:
        tau = int(round(float(np.median(intervals)) * fs / 3.0))
        start = int(beats[0]["foot_index"])
        stop = min(int(beats[-1]["foot_index"] + len(beats[-1]["beat"])), filtered.size)
        projected = spar_projection(filtered[start:stop], tau)
        if projected is not None:
            result["spar_v"], result["spar_w"] = projected
            result["spar_tau_ms"] = tau / fs * 1000.0

    lag = _lag_ms(fg, fi, fs)
    if lag is not None:
        features["green_ir_lag_ms"] = lag

    features.update(
        estimate_hemoglobin(
            features.get("pi_green_pct"),
            features.get("pi_red_pct"),
            features.get("pi_ir_pct"),
            dc_red=features.get("dc_red"),
            dc_ir=features.get("dc_ir"),
            scenarios=False,
        )
    )

    result["features"] = features
    result["dc"] = {"green": dc_g, "red": dc_r, "ir": dc_i}
    return result


def stiffness_index(delta_t_ms, stature_cm):
    """SI = stature / ΔT on one finger. Stature must be measured. This is not aortic PWV."""
    if delta_t_ms is None or stature_cm is None or delta_t_ms <= 0 or stature_cm <= 0:
        return None
    return (stature_cm / 100.0) / (delta_t_ms / 1000.0)


MEANINGS = [
    ("hr_bpm", "Heart rate", "bpm", "Beats per minute from the median gap between systolic peaks. The gap is timed by the measured sample clock."),
    ("ibi_ms", "Pulse interval", "ms", "Median time from one systolic peak to the next, on the measured sample clock."),
    ("sdnn_ms", "SDNN", "ms", "Standard deviation of the pulse intervals. Overall spread of the intervals in this window. Pulse-rate variability."),
    ("rmssd_ms", "RMSSD", "ms", "Root mean square of successive differences. The beat-to-beat change in the pulse interval."),
    ("pnn50_pct", "pNN50", "%", "Percentage of successive pulse intervals that differ by more than 50 ms."),
    ("sdsd_ms", "SDSD", "ms", "Standard deviation of successive pulse-interval differences. The spread of the beat-to-beat change."),
    ("sd1_ms", "Poincaré SD1", "ms", "Short-axis width of the interval pairs. The beat-to-beat scatter, SDSD divided by sqrt(2)."),
    ("sd2_ms", "Poincaré SD2", "ms", "Long-axis width of the interval pairs. The slower spread of the intervals in this window."),
    ("sd1_sd2", "SD1/SD2", "", "Short-axis width divided by long-axis width. Blank when either axis is missing."),
    ("crest_ms", "Rise time", "ms", "PWB to PWSP on this measured beat."),
    ("vpg_ms", "VPG peak", "ms", "Time of the maximum first derivative, Elgendi's velocity photoplethysmogram."),
    ("vpg_amp", "Maximum slope", "a.u./s", "Height of the first-derivative peak on this measured beat."),
    ("apg_slope_bd", "APG slope b–d", "a.u./s²", "Slope of the second derivative from b to d. Blank when either wave is missing."),
    ("pwd_ms", "PWD", "ms", "Pulse-wave begin to pulse-wave end on this measured beat."),
    ("tsys_ms", "Systolic time", "ms", "Foot to the dicrotic notch, when the notch is distinct."),
    ("tdia_ms", "Diastolic time", "ms", "Dicrotic notch to the next foot."),
    ("width50_ms", "Width at half height", "ms", "How long the beat stays above half its systolic height."),
    ("width75_ms", "Width near the top", "ms", "How long the beat stays above three quarters of its systolic height. Blank when the top is too brief to cross that level twice."),
    ("upstroke_fraction", "Upstroke share", "", "Crest time divided by the whole beat. The share of this beat spent rising."),
    ("mean_upstroke", "Average rising slope", "a.u./s", "Systolic height divided by crest time. The average rise, separate from the single steepest point."),
    ("notch_height_pct", "Notch height", "%", "Height of the dicrotic notch above the pulse onset, as a percentage of the systolic peak. Blank when the notch is not distinct."),
    ("diastole_fraction", "Diastolic share", "", "Time after the notch divided by the whole beat. Blank when the notch is not distinct."),
    ("delta_t_ms", "PPT", "ms", "PWSP to PWDP on this finger. Not a transit time between two sites."),
    ("pulse_amp", "PWA", "a.u.", "Height of PWSP above PWB on this measured beat."),
    ("reflection_index_pct", "Reflection index", "%", "Diastolic-peak amplitude divided by systolic-peak amplitude."),
    ("augmentation_index_pct", "Augmentation index", "%", "How far the systolic peak stands above the diastolic peak, relative to systole."),
    ("ipa", "Area ratio", "", "Diastolic area divided by systolic area, split at the notch."),
    ("area_sys", "Systolic area", "a.u.·s", "Area from the foot to the notch, or to the systolic peak when the notch is absent."),
    ("area_dia", "Diastolic area", "a.u.·s", "Area from the notch to the next foot. Blank when the notch is not distinct."),
    ("b_over_a", "b/a", "", "APG b wave over the a wave. Blank when the b wave is not distinct."),
    ("c_over_a", "c/a", "", "APG c wave over the a wave. Blank when the c wave is not distinct."),
    ("d_over_a", "d/a", "", "APG d wave over the a wave. Blank when the d wave is not distinct."),
    ("e_over_a", "e/a", "", "APG e wave over the a wave. Blank when the e wave is not distinct."),
    ("f_over_a", "f/a", "", "APG f wave over the a wave. Blank when the f wave is not distinct."),
    ("a_ms", "a-wave time", "ms", "Time from pulse onset to the a wave, the early positive peak of the second derivative."),
    ("b_ms", "b-wave time", "ms", "Time from pulse onset to the b wave, the first negative trough after a. Blank when b is not distinct."),
    ("c_ms", "c-wave time", "ms", "Time from pulse onset to the c wave. Blank when c is not distinct."),
    ("d_ms", "d-wave time", "ms", "Time from pulse onset to the d wave. Blank when d is not distinct."),
    ("e_ms", "e-wave time", "ms", "Time from pulse onset to the e wave. Blank when e is not distinct."),
    ("f_ms", "f-wave time", "ms", "Time from pulse onset to the f wave. Blank when f is not distinct."),
    ("ab_ms", "a-to-b time", "ms", "Time from the a wave to the b wave. Blank when either wave is missing."),
    ("aging_index", "Aging index", "", "(b−c−d−e)/a. Blank unless a, b, c, d, and e are all distinct on this beat."),
    ("pi_green_pct", "Perfusion index, green", "%", "Pulsatile green amplitude over its steady baseline. Allen's AC/DC."),
    ("pi_red_pct", "Perfusion index, red", "%", "Pulsatile red amplitude over its steady baseline."),
    ("pi_ir_pct", "Perfusion index, infrared", "%", "Pulsatile infrared amplitude over its steady baseline."),
    ("dc_green", "DC, green", "mV", "Steady green level. Allen's non-pulsatile component."),
    ("dc_red", "DC, red", "counts", "Steady red level. A low value means the MAX30102 is not covered."),
    ("dc_ir", "DC, infrared", "counts", "Steady infrared level."),
    ("pvi_pct", "Pleth variability", "%", "Swing of beat-to-beat perfusion across the beats now on screen."),
    ("red_ir_corr", "Red–infrared correlation", "", "Correlation of the cardiac-band red and infrared pulses. Near 1 means both wavelengths are the same pulse."),
    ("ratio_R", "Optical ratio R", "", "Red pulsatile swing over infrared pulsatile swing, both divided by their own baseline, at the measured heart rate."),
    ("spo2_pct", "SpO2", "%", "Maxim's quadratic from that red/infrared ratio. Reported when the pulse swing is large enough for the curve."),
    ("resp_per_min", "Respiratory intensity", "/min", "RIIV. A clear 6–30/min peak in the slow baseline of this recording."),
    ("riav_per_min", "Respiratory amplitude", "/min", "RIAV. A clear breath-rate peak in the beat-to-beat pulse height. Blank when it is not distinct."),
    ("rifv_per_min", "Respiratory frequency", "/min", "RIFV. A clear breath-rate peak in the pulse intervals. Blank when it is not distinct."),
    ("green_ir_lag_ms", "Green-to-infrared lag", "ms", "Delay between the two optical pulses. Not a two-site pulse-wave velocity."),
    ("area_total", "Total pulse area", "a.u.·s", "Systolic area plus diastolic area. Blank when the notch does not split the beat."),
    ("systolic_area_pct", "Systolic area share", "%", "Systolic area as a percentage of the whole pulse area. Blank when the notch does not split the beat."),
    ("sqi_skew", "SQI skewness", "", "Skewness of the latest measured beat. A fingertip pulse is usually positive. A small negative value can still pass when the beat repeats."),
    ("sqi_kurtosis", "SQI kurtosis", "", "Excess kurtosis of the latest measured beat."),
    ("sqi_band", "SQI cardiac share", "", "Power from 0.7–3.5 Hz divided by power from 0.5–8 Hz."),
    ("sqi_template", "SQI template match", "", "Correlation of the latest beat with the mean of the beats on screen."),
    ("sqi_pass", "SQI pass", "", "Yes when skewness, cardiac share, and template match support a pulse. Required before a clip opens."),
    ("prv_lf_ms2", "PRV low frequency", "ms²", "Pulse-rate variability, low frequency: power from 0.04–0.15 Hz in this session's pulse intervals. Blank before two minutes."),
    ("prv_hf_ms2", "PRV high frequency", "ms²", "Pulse-rate variability, high frequency: power from 0.15–0.40 Hz in this session's pulse intervals. Blank before two minutes."),
    ("prv_lfhf", "PRV LF/HF", "", "Pulse-rate variability, low-frequency power divided by high-frequency power, after two minutes of intervals."),
    ("model_hb_uncalibrated_g_dl", "Uncalibrated hemoglobin", "g/dL", "Best ghost-mold reading from this finger, saved so it can be compared later with a laboratory hemoglobin. It is not a blood-draw result."),
    ("model_hb_at_edge", "Reading on the search edge", "", "Yes when the best reading sits on 7 or 22 g/dL. The pulses are pushing outside the search, so do not treat that row as a stable value for the laboratory comparison."),
    ("model_hb_g_dl", "Hemoglobin", "g/dL", "Whole-blood hemoglobin from the ghost-mold fit. Assumes 33 g/dL inside the cell, a discocyte, 1% carboxyhemoglobin, 0.5% methemoglobin, and light skin. Blank when the pulses do not pin one concentration. Not a blood draw."),
    ("model_hb_low_g_dl", "Hemoglobin, low", "g/dL", "Lowest hemoglobin that still matches these pulses about as well, with cell volume and saturation held at the best fit."),
    ("model_hb_high_g_dl", "Hemoglobin, high", "g/dL", "Highest hemoglobin that still matches these pulses about as well."),
    ("model_hb_assumption_low_g_dl", "Hemoglobin, other blood", "g/dL", "Lowest hemoglobin if MCHC, carbon monoxide, methemoglobin, melanin, cell shape, hemolysis, jaundice, venous saturation, the green LED, or the green-module gain is changed."),
    ("model_hb_assumption_high_g_dl", "Hemoglobin, other blood high", "g/dL", "Highest hemoglobin under that same set of physiological changes."),
    ("model_hct_pct", "Hematocrit, calculated", "%", "Hemoglobin divided by 33 g/dL inside the cell. Not a spun hematocrit. Blank when hemoglobin is not pinned."),
    ("model_mcv_fl", "MCV", "fL", "Mean cell volume when the pulses choose one. Blank when green, red, and infrared do not separate cell size. Not a Coulter volume."),
    ("model_mcv_low_fl", "MCV, low", "fL", "Smallest cell volume that still matches these pulses."),
    ("model_mcv_high_fl", "MCV, high", "fL", "Largest cell volume that still matches these pulses."),
    ("model_mch_pg", "MCH, calculated", "pg", "Hemoglobin per cell from the pinned MCV and 33 g/dL. Blank when MCV is not pinned."),
    ("mold_volume_fl", "Mold volume", "fL", "Volume of the Evans–Fung cell used for the optical density. It stays at the calculated disc, about 94 fL, when the pulses do not choose another volume."),
    ("mold_area_um2", "Mold surface", "µm²", "Surface area of that cell."),
    ("mold_chord_um", "Mold path", "µm", "Mean distance a ray travels inside the cell, four times volume divided by area."),
    ("mold_od_green_mod", "Mold density, green", "mOD", "Optical density of one filled cell minus the empty ghost, in thousandths, at the green LED."),
    ("mold_od_red_mod", "Mold density, red", "mOD", "Same cell, at 660 nm."),
    ("mold_od_ir_mod", "Mold density, infrared", "mOD", "Same cell, at 880 nm."),
    ("model_so2_pct", "Functional saturation", "%", "Oxygen saturation of the hemoglobin that can bind oxygen, from the same fit. Carbon monoxide and methemoglobin are assumed, not measured. Not a calibrated oximeter."),
    ("model_fit_rms", "Mold fit residual", "", "How far the three perfusion indices sit from the best ghost-mold pulse. Zero is an exact match."),
    ("model_pulse_volume_pct", "Pulse blood volume", "%", "Fitted change in blood volume as a percent of the tissue, the scale that matches the size of the pulses."),
    ("model_trusted", "Hemoglobin pinned", "", "Yes when the green pulse is usable and the hemoglobin span is narrow."),
    ("model_green_used", "Green light used", "", "Yes when the green perfusion index entered the fit. A railed or enormous green signal is left out."),
    ("model_dpf_green", "Path factor, green", "", "Differential pathlength factor at the green LED. Optode gap times this factor is the path in the modified Beer–Lambert law. Delpy and colleagues defined that factor from time of flight."),
    ("model_dpf_red", "Path factor, red", "", "Same factor at 660 nm. The short LED-to-photodiode gap is kept in the formula."),
    ("model_dpf_ir", "Path factor, infrared", "", "Same factor at 880 nm."),
    ("mold_scatter_ratio", "Filled over ghost scatter", "", "Red-cell scattering divided by the empty mold's scattering, at 660 nm. The empty cell is the structural baseline."),
    ("tree_anemia", "Anemia cutoff", "", "WHO adult line applied to the whole hemoglobin span. Under 12 means both the women's and the men's cutoffs are crossed. Over 13 means neither is. 12 to 13 is anemic only for men. Open means the span crosses a line."),
    ("tree_severity", "Anemia severity", "", "WHO bands on that span: severe under 8 g/dL, moderate from 8 up to 11, mild from 11 to the sex-specific line. Open when the span covers more than one band."),
    ("tree_size", "Cell size", "", "Micro under 80 fL, normo 80–100 fL, macro over 100 fL. Open when the MCV span covers more than one class."),
    ("tree_hct_low_pct", "Hematocrit, low", "%", "Lowest hematocrit on the hemoglobin span, using 33 g/dL inside the cell."),
    ("tree_hct_high_pct", "Hematocrit, high", "%", "Highest hematocrit on the hemoglobin span."),
    ("tree_rbc_low", "Red-cell count, low", "10⁶/µL", "Lowest red-cell count on the hemoglobin and MCV rectangle. Count = 10 × hematocrit% / MCV."),
    ("tree_rbc_high", "Red-cell count, high", "10⁶/µL", "Highest red-cell count on that rectangle."),
    ("tree_mentzer_low", "Mentzer index, low", "", "Lowest MCV / red-cell count on that rectangle. Under 13 is the thalassemia-trait side of the screen."),
    ("tree_mentzer_high", "Mentzer index, high", "", "Highest MCV / red-cell count on that rectangle. 13 or above is the iron-deficiency side of the screen."),
    ("tree_mentzer_screen", "Mentzer screen", "", "Under 13, 13 or more, or open when the rectangle crosses 13. Used only after a count has shown microcytic anemia."),
    ("tree_next", "Next test on this branch", "", "Ferritin if the span is microcytic anemia, reticulocytes if normocytic, B12 and folate if macrocytic. This sensor does not run that test."),
    ("lit_ratio_red_ir", "Red/infrared ratio", "", "Perfusion index of red divided by infrared. In this mold the ratio tracks saturation and barely tracks hemoglobin."),
    ("lit_mold_ratio_97", "Mold ratio at 97%", "", "Red/infrared ratio this mold predicts at 97% saturation, 13.5 g/dL, and 90 fL."),
    ("lit_mold_ratio_50", "Mold ratio at 50%", "", "The same prediction at 50% saturation."),
    ("lit_ratio_lesson", "What the ratio can support", "", "Where this clip's ratio sits on the mold, and the published limit of a calibrated noninvasive hemoglobin."),
    ("lit_hb_place", "Published hemoglobin intervals", "", "Where a settled span would sit on WHO 2024 and on published adult intervals. Not placed when the search is on the wall."),
    ("lit_mcv_place", "Published MCV intervals", "", "Coulter intervals from the same studies. Wider than 16 fL means these LEDs did not pin a cell volume."),
]

DISPLAY_GROUPS = [
    ("Rate", ["hr_bpm", "ibi_ms", "sdnn_ms", "rmssd_ms", "pnn50_pct"]),
    (
        "This beat",
        [
            "crest_ms", "pwd_ms", "tsys_ms", "tdia_ms", "delta_t_ms", "pulse_amp",
            "width50_ms", "width75_ms", "upstroke_fraction", "mean_upstroke",
            "notch_height_pct", "diastole_fraction",
        ],
    ),
    (
        "Shape of this beat",
        [
            "vpg_ms", "vpg_amp", "apg_slope_bd", "reflection_index_pct", "augmentation_index_pct",
            "ipa", "area_sys", "area_dia", "area_total", "systolic_area_pct",
            "b_over_a", "c_over_a", "d_over_a", "e_over_a", "f_over_a", "aging_index",
            "a_ms", "b_ms", "c_ms", "d_ms", "e_ms", "f_ms", "ab_ms",
        ],
    ),
    (
        "Light",
        [
            "dc_green", "dc_red", "dc_ir", "pi_green_pct", "pi_red_pct", "pi_ir_pct",
            "pvi_pct", "red_ir_corr", "ratio_R", "spo2_pct", "green_ir_lag_ms",
        ],
    ),
    (
        "Hemoglobin and cell volume",
        [
            "model_hb_uncalibrated_g_dl", "model_hb_at_edge", "model_hb_g_dl", "model_hb_low_g_dl", "model_hb_high_g_dl",
            "model_hct_pct", "model_so2_pct",
            "model_mcv_fl", "model_mcv_low_fl", "model_mcv_high_fl", "model_mch_pg",
            "mold_volume_fl", "mold_area_um2", "mold_chord_um",
            "mold_od_green_mod", "mold_od_red_mod", "mold_od_ir_mod",
            "model_pulse_volume_pct", "model_fit_rms", "model_trusted", "model_green_used",
            "model_dpf_green", "model_dpf_red", "model_dpf_ir", "mold_scatter_ratio",
        ],
    ),
    (
        "Anemia tree",
        [
            "tree_anemia", "tree_severity", "tree_size",
            "tree_hct_low_pct", "tree_hct_high_pct",
            "tree_rbc_low", "tree_rbc_high",
            "tree_mentzer_low", "tree_mentzer_high", "tree_mentzer_screen",
            "tree_next",
        ],
    ),
    (
        "Published blood values",
        [
            "lit_ratio_red_ir", "lit_mold_ratio_97", "lit_mold_ratio_50",
            "lit_ratio_lesson", "lit_hb_place", "lit_mcv_place",
        ],
    ),
    (
        "Breath and quality",
        [
            "resp_per_min", "riav_per_min", "rifv_per_min",
            "sqi_pass", "sqi_skew", "sqi_kurtosis", "sqi_band", "sqi_template",
            "prv_lf_ms2", "prv_hf_ms2", "prv_lfhf",
        ],
    ),
]
