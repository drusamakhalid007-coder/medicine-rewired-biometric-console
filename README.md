# Medicine Rewired — Multimodal Biometric Console

[![License: MIT](https://img.shields.io/badge/Code-MIT-0E7490.svg)](LICENSE)
[![Hardware: CC-BY-4.0](https://img.shields.io/badge/CAD-CC--BY--4.0-0284C7.svg)](LICENSE)
[![Prototype](https://img.shields.io/badge/Stage-Translational_Research_Prototype-amber.svg)](docs/LIMITATIONS.md)

**Author:** Dr. Usama Khalid, MBBS ([www.medicinerewired.com](https://www.medicinerewired.com) | Lahore, Pakistan)

Open hardware, embedded firmware, deterministic multi-derivative signal processing, Evans–Fung optical hemoglobin biophysical modeling, TPMS Gyroid 3D-printable enclosure (`AURA V2`), and Edge-to-Cloud neural co-learning pipeline for synchronized **tri-wavelength PPG (525/660/880 nm)** and **surface EMG (20–450 Hz)** acquisition.

---

## System Architecture

1. **Acquisition Front-End (`firmware/esp32s3_ppg/`):**
   - **MCU:** ESP32-S3-N16R8 FreeRTOS (`main.c`, `max30102.c`, `wifi_link.c`, `ble_link.c`).
   - **Optics:** Co-packaged `MAX30102` (660 nm Red + 880 nm IR, I²C GPIO 8/9, 18-bit FIFO) + discrete `525–530 nm` Green LED sensor (`ADC_CHANNEL_3` GPIO 4, curve-calibrated mV).
   - **Myoelectric:** Surface EMG (`Muscle Sensor V3`, ±9 V dual supply, 1–2 kHz ADC capture).
   - **Transport:** Wi-Fi TCP socket (port `8765`, CSV telemetry `P,<seq>,<t_us>,<green>,<word0>,<word1>`) + BLE Nordic UART Service (`6e400003-...`, 20-byte packed `<IIHHII>` frames).
2. **AURA V2 Parametric CAD Enclosure (`cad/aura_v2/`):**
   - Procedural TPMS Gyroid lattice chassis sized around the `90 × 150 mm` perfboard + dual `9 V` slide-out sleds + USB-C cowls + toroidal MAX30102 light-isolating optical well (`45°` baffle).
   - Watertight 4-plate printable generators (`generate_aura_v2_cad.py`, `render_aura_v2_studio.py`, `README_GIVE_TO_3D_PRINTER.md`).
3. **Edge Processing on Raspberry Pi Zero W (`host/`):**
   - `ppg_features.py`: Zero-phase 0.5–8 Hz Butterworth + `sym4` DWT display, Maxim quadratic `SpO2`, 0th–4th order derivatives (VPG `u`, APG `a–f`, Aging Index `(b-c-d-e)/a`, Jerk/Snap), PRV (`SDNN`, `RMSSD`, `SD1/SD2`, LF/HF), and SPAR attractor ($	au = T/3$).
   - `emg_features.py`: Time-domain (`RMS`, `MAV`, `iEMG`, `WL`, `ZC`, `SSC`, `WAMP`, `DASDV`), Welch spectral (`MNF`, `MDF`, `PKF`), `db4` 4-level DWT/WPT energies, `AR(4/9)` cepstrum, and nonlinear complexity (`SampEn`, `ApEn`, `Hurst`, `Higuchi FD`).
   - `ghost_mold.py`: Evans–Fung biconcave RBC inverse solver coupling Prahl/Zijlstra hemoglobin extinction, Barer refractive index contrast, and Delpy differential pathlength factors.
   - `sense_learn.py` & `nextion_link.py`: 8-feature shrunk-Gaussian Mahalanobis quality gate ($D^2 \le 30.23$ on $n=394$ accepted windows) and Nextion UART HUD enforcing strict `--` suppression on uncalibrated/artifacted frames.
   - `cloud_sync.py` & `lab_ledger.py`: SHA-256 HTTPS upstream sync and paired venous CBC ingestion (`Hb`, `Hct`, `RBC`, `MCV`, `MCH`, `MCHC`) for prospective `GhostNet-Edge` residual calibration.

---

## Repository Layout

- `firmware/esp32s3_ppg/` — ESP-IDF C firmware (`wifi_secret.h.example` template; secrets excluded)
- `host/` — Python DSP, biophysical inversion, Edge-ML gate, cloud sync, Nextion bridge, and unit tests
- `deploy/pi/` — Templated Raspberry Pi Zero W `systemd` service definitions
- `cad/aura_v2/` — Parametric NumPy-VTK/STL 3D CAD generators (`PRINT_1`–`PRINT_4`) and showcase sheet
- `data/` — Representative recorded PPG (`pulse-*.csv`), sEMG (`emg-*.csv`), `sense_model.json`, and Subject 1 lab comparison files
- `manuscript/` — Full peer-review preprint PDF, markdown source, empirical audit JSON, and 300 DPI publication figures

---

## Honest Scope & Clinical Disclaimer

This repository documents an active translational engineering research instrument built by a single physician-engineer. As detailed in Section 6 of the accompanying manuscript and `docs/LIMITATIONS.md`, uncalibrated three-wavelength optical hemoglobin inversion across self-recordings remains **non-unique** (bimodal convergence vs. Subject 1 venous reference `15.6 g/dL`) prior to paired multi-subject venous CBC calibration (`lab_ledger.py`). No clinical decisions should be made from uncalibrated outputs; the device displays `--` whenever artifact gates trigger.

---

## Quick Verification

```bash
python -m unittest discover -s host -p "test_*.py"
```
