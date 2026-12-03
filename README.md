# BASIRA (بصيرة) — Adaptive Closed-Loop Study Headband

**بصيرة** حزام رأس ذكي للطلاب يقرأ إشارات الدماغ (EEG) والقلب (PPG)، ويكتشف حالتك كل ثانيتين (هادئ، مركّز، مشتّت، متوتر)، ثم يتدخل بلطف: جلسة تنفّس عند التوتر، وتنبيه خفيف عند التشتت، وجلسة تعافٍ بعد المذاكرة، ويتعلّم ما يناسبك.

**BASIRA** is a study headband that reads brain (EEG) and heart (PPG) signals, detects the user's state every 2 s, and closes the loop with gentle interventions that it personalises over time.

## Live demo · العرض المباشر

| | Link |
|---|---|
| 📱 App prototype — Arabic · Light | [Open](https://www.figma.com/proto/TtQpwWkhUuY4Of2oq3D94W?node-id=12-51&starting-point-node-id=12-51&scaling=scale-down) |
| 📱 App prototype — Arabic · Dark | [Open](https://www.figma.com/proto/TtQpwWkhUuY4Of2oq3D94W?node-id=13-2686&starting-point-node-id=13-2686&scaling=scale-down) |
| 📱 App prototype — English · Light | [Open](https://www.figma.com/proto/TtQpwWkhUuY4Of2oq3D94W?node-id=6-31&starting-point-node-id=6-31&scaling=scale-down) |
| 📱 App prototype — English · Dark | [Open](https://www.figma.com/proto/TtQpwWkhUuY4Of2oq3D94W?node-id=13-5293&starting-point-node-id=13-5293&scaling=scale-down) |
| 🎨 Full design file (Figma) | [Open](https://www.figma.com/design/TtQpwWkhUuY4Of2oq3D94W) |
| 📊 Dashboard (Streamlit) | [Open](https://hacathon-rz7kqnsyj2tfn7jszcpg3t.streamlit.app/) |

> The prototype auto-plays a full study session (calibration → focus → distraction nudge → stress + breathing → headband slip alert → recovery → report). Numbers on the screens come from our simulation run below.

## Key results

| Check | Result |
|---|---|
| PPG heart rate vs real ECG (NeuroKit2 recording) | **0.25 bpm** error · RMSSD error 9.4 ms |
| SQI on real PPG with added motion | flags **83%** of corrupted beats, only **1%** of clean ones · HR error 1.01 → **0.45 bpm** |
| Headband slip, without vs with SQI | false stress windows **28 → 0** · HR read 139 → **73 bpm** |
| Closed loop (simulated user) | 2/2 stress episodes detected (50–54 s) · distraction in 14 s · recovery extended twice, ended in 9 min |

![Closed-loop session](figures/4_closed_loop_timeline.png)
![SQI with vs without](figures/7_sqi_with_vs_without.png)

Hackathon prototype for a headband that reads EEG + PPG, detects the user's state
(CALM / FOCUSED / DISTRACTED / STRESS) and runs a closed loop of interventions
(guided breathing, haptic focus nudges, recovery sessions).

## Contents
- `neuroband_analysis.py` — full pipeline: real-data PPG check, signal cleaning, personal baseline, state engine, closed loop
- `figures/` — generated results and `summary.json`
- `app.py`, `i18n.py`, `assets/`, `data/` — bilingual (AR/EN) Streamlit dashboard (see below)
- `system_architecture.png` / `.pdf` — system architecture diagram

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

## Run
```bash
pip install -r requirements.txt
python neuroband_analysis.py                 # full demo, figures in ./figures
python neuroband_analysis.py --no-real       # skip the real-PPG download
python neuroband_analysis.py --muse rec.csv  # replay a Mind Monitor CSV
python neuroband_analysis.py --no-ablation   # skip the 'without SQI' comparison run
```

## Dashboard · لوحة العرض
A bilingual (Arabic | English) presentation dashboard built on `neuroband_analysis.py` (the algorithm is imported unchanged), styled after the BASIRA app design. Pages: live session replay, signal quality (with vs without SQI), personalisation & recovery, validation on real data, and the honesty note.

```bash
pip install -r requirements.txt
streamlit run app.py          # opens at http://localhost:8501/?lang=ar&present=1
python precompute.py          # refresh the cached results in data/ after changing the algorithm
```

> Note: the closed-loop demo uses a simulated user; part 1 uses a real ECG+PPG recording. Not a clinical validation.
