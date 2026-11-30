# NeuroBand — Signal Analysis & Closed-Loop Prototype

Hackathon prototype for a headband that reads EEG + PPG, detects the user's state
(CALM / FOCUSED / DISTRACTED / STRESS) and runs a closed loop of interventions
(guided breathing, haptic focus nudges, recovery sessions).

## Contents
- `neuroband_analysis.py` — full pipeline: real-data PPG check, signal cleaning, personal baseline, state engine, closed loop
- `figures/` — generated results and `summary.json`

## Signal Quality Index (SQI)
Every 2-s window gets a 0–1 quality score before any decision is made:
- **EEG, per electrode:** mains hum in the raw signal (loose / dry electrode), muscle (EMG, 30–45 Hz) share, flat or saturated signal, and the fraction of samples rejected for blinks or motion.
- **PPG, per beat:** correlation of each beat with the user's own pulse template. Clean beats are r ≥ 0.8.

What the SQI controls:
- If the score is below 0.5, no state decision is made.
- A bad electrode is dropped and the device continues on the good one.
- Calibration only learns from windows with SQI ≥ 0.7.
- The intervention learner ignores episodes that it could not measure.
- After 20 s of bad signal the device sends `check_fit`, an amber LED that tells the user to adjust the band.

Results (`figures/6_sqi_real_ppg.png`, `figures/7_sqi_with_vs_without.png`):
- **Real PPG with added motion artifacts:** the SQI flags 83% of the corrupted beats and only 1% of the clean ones. HR error falls from 1.01 to 0.45 bpm, and RMSSD error from 19.1 to 13.3 ms.
- **Headband slip in the closed loop, without SQI:** HR reads 139 bpm, 28 windows are labelled STRESS, a false calm session runs, and the learner is corrupted.
- **Same slip with SQI:** 0 false stress windows and HR stays at 73 bpm. AF8 is dropped and the user gets a `check_fit` alert.
- `system_architecture.png` / `.pdf` — system architecture diagram

## Run
```bash
pip install -r requirements.txt
python neuroband_analysis.py                 # full demo, figures in ./figures
python neuroband_analysis.py --no-real       # skip the real-PPG download
python neuroband_analysis.py --muse rec.csv  # replay a Mind Monitor CSV
python neuroband_analysis.py --no-ablation   # skip the 'without SQI' comparison run
```

> Note: the closed-loop demo uses a simulated user; part 1 uses a real ECG+PPG recording. Not a clinical validation.
