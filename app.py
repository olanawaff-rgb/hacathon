"""
BASIRA (بصيرة): bilingual (Arabic / English) presentation dashboard.

Run:  streamlit run app.py

The dashboard imports `neuroband_analysis.py` unchanged and only *displays*
what it computes. All visible text lives in `i18n.py`.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import neuroband_analysis as nb
from i18n import has, tr

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
ARCH_IMG = HERE / "system_architecture.png"

STATES = nb.STATE_NAMES
STATE_COLORS = dict(nb.STATE_COLORS)
CALIB_COLOR = "#9E9E9E"
STATE_TEXT = {"CALM": "#fff", "FOCUSED": "#fff", "DISTRACTED": "#1A2733", "STRESS": "#fff", "CALIB": "#fff"}
STATE_ICONS = {"CALM": "🌿", "FOCUSED": "🎯", "DISTRACTED": "💭", "STRESS": "⚡", "CALIB": "🧭"}
MODE_ICONS = {"MONITOR": "👁️", "CALM_SESSION": "🌬️", "RECOVERY": "🌙", "CALIBRATION": "🧭"}

CMD_STYLE = {  # icon, colour, severity
    "calibration_done": ("🧭", "#546E7A", "info"),
    "focus_nudge": ("📳", STATE_COLORS["DISTRACTED"], "notice"),
    "calm_start": ("🌬️", STATE_COLORS["STRESS"], "action"),
    "calm_end": ("⏹️", STATE_COLORS["CALM"], "info"),
    "check_fit": ("⚠️", "#E65100", "warning"),
    "fit_ok": ("✅", STATE_COLORS["CALM"], "info"),
    "recovery_start": ("🌙", "#6A1B9A", "action"),
    "recovery_extend": ("⏳", "#8E24AA", "notice"),
    "recovery_end": ("🏁", "#6A1B9A", "info"),
}
SEV_COLORS = {"action": "#C62828", "warning": "#E65100", "notice": "#F9A825", "info": "#546E7A"}
LED_COLORS = {"soft_white": "#FFF8E1", "amber": "#FFB300", "dim_purple": "#9C6ADE", "off": "#3A3F47"}

PAGES = ["overview", "live", "app", "alerts", "sqi", "personal", "valid", "honesty"]
PAGE_KEYS = {"overview": "nav_overview", "live": "nav_live", "app": "nav_app", "alerts": "nav_alerts", "sqi": "nav_sqi",
             "personal": "nav_personal", "valid": "nav_valid", "honesty": "nav_honesty"}
SPEEDS = [1, 2, 5, 10, 20, 30, 60]
SVG_ANIM = """
@keyframes nb-breathe { 0%,100% { transform: scale(1); opacity: .35; } 40% { transform: scale(1.6); opacity: .05; } }
@keyframes nb-pulse { 0% { transform: scale(1); opacity: .9; } 100% { transform: scale(2.4); opacity: 0; } }
@keyframes nb-glow { 0%,100% { opacity: .55; } 50% { opacity: 1; } }
@keyframes nb-wave { 0%,100% { opacity: .15; } 50% { opacity: 1; } }
.nb-ring { transform-box: fill-box; transform-origin: center; }
.nb-ring.breathe { animation: nb-breathe 10s ease-in-out infinite; }
.nb-ring.single { animation: nb-pulse 1.1s ease-out 3; }
.nb-ring.double { animation: nb-pulse .55s ease-out 6; }
.nb-led.on { animation: nb-glow 2.4s ease-in-out infinite; }
.nb-wave1 { animation: nb-wave 1.2s ease-in-out infinite; }
.nb-wave2 { animation: nb-wave 1.2s ease-in-out .4s infinite; }
"""
TICK_S = 1.0          # live replay refresh period (wall-clock seconds)

st.set_page_config(page_title="BASIRA · بصيرة", page_icon="🧠", layout="wide",
                   initial_sidebar_state="expanded")


# =============================================================================
# Data (cached on disk, so the app opens fast and works offline)
# =============================================================================
@st.cache_data(show_spinner=False, persist="disk")
def load_sim(use_sqi: bool) -> dict:
    """One full closed-loop run of the unchanged algorithm."""
    res = nb.run_closed_loop(use_sqi=use_sqi, verbose=False)
    log = pd.DataFrame(res["log"])
    return {
        "log": log,
        "commands": [dict(c) for c in res["commands"]],
        "episodes": [dict(e) for e in res["episodes"]],
        "learner_value": {k: float(v) for k, v in res["learner"].value.items()},
        "learner_n": {k: int(v) for k, v in res["learner"].n.items()},
        "recovery_checks": [dict(c) for c in res["recovery_checks"]],
    }


@st.cache_data(show_spinner=False, persist="disk")
def load_real() -> dict:
    """PPG-vs-ECG check on the real NeuroKit2 recording (needs the download once).
    Raises on failure, so a failure is never cached."""
    FIG_DIR.mkdir(exist_ok=True)
    nb.OUT_DIR = str(FIG_DIR)
    with contextlib.redirect_stdout(io.StringIO()):
        return nb.validate_on_real_ppg()


@st.cache_data(show_spinner=False)
def load_summary_file() -> dict:
    for p in (FIG_DIR / "summary.json", HERE / "summary.json"):
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return {}


@st.cache_data(show_spinner=False)
def slip_window_min() -> tuple[float, float]:
    """Read the headband-slip interval from the simulator itself."""
    saved = nb.RNG
    nb.RNG = np.random.default_rng(0)
    try:
        a, b = nb.SignalGenerator(300).slip
    finally:
        nb.RNG = saved
    return a / 60.0, b / 60.0


def get_real(summary: dict) -> tuple[dict, bool]:
    """Real-data metrics: live recompute if possible, else summary.json."""
    ss = st.session_state
    if not ss.get("real_failed"):
        try:
            with st.spinner(tr("loading_real", lang())):
                return load_real(), True
        except Exception:  # offline, or neurokit2 missing
            ss["real_failed"] = True
    return summary.get("real_ppg_check", {}), False


def build_summary(sim: dict, sim_off: dict) -> dict:
    """summary.json, with any missing section recomputed by the script's own reports."""
    s = dict(load_summary_file())
    as_res = lambda r: {"log": r["log"].replace({np.nan: None}).to_dict("records"),
                        "commands": r["commands"], "episodes": r["episodes"]}
    if "events" not in s:
        s["events"] = nb.event_report(as_res(sim))
    if "window_level" not in s:
        s["window_level"] = nb.accuracy_report(as_res(sim))
    if "signal_quality" not in s:
        s["signal_quality"] = nb.sqi_report(as_res(sim))
    if "device_commands" not in s:
        s["device_commands"] = len(sim["commands"])
    if "learned_intervention_values" not in s:
        s["learned_intervention_values"] = {k: round(v, 2) for k, v in sim["learner_value"].items()}
    slip_key = next((k for k in s if k.startswith("headband_slip")), None)
    if slip_key is None:
        slip_key = "headband_slip"
        s[slip_key] = {"with_sqi": nb.slip_report(as_res(sim)), "without_sqi": nb.slip_report(as_res(sim_off))}
    s["_slip"] = s[slip_key]
    if "learned_intervention_values_without_sqi" not in s:
        s["learned_intervention_values_without_sqi"] = {k: round(v, 2) for k, v in sim_off["learner_value"].items()}
    return s


def ensure_fig7(sim: dict, sim_off: dict):
    path = FIG_DIR / "7_sqi_with_vs_without.png"
    if path.exists():
        return
    try:
        FIG_DIR.mkdir(exist_ok=True)
        nb.OUT_DIR = str(FIG_DIR)
        r = lambda x: {"log": x["log"].replace({np.nan: None}).to_dict("records"), "commands": x["commands"]}
        nb.fig_sqi_ablation(r(sim), r(sim_off))
    except Exception:
        pass


# =============================================================================
# Small helpers
# =============================================================================
def lang() -> str:
    return st.session_state.get("lang", "ar")


def T(key: str, lg: str | None = None, **kw) -> str:
    return tr(key, lg or lang(), **kw)


def mmss(t: float) -> str:
    t = int(round(t))
    return f"{t // 60:02d}:{t % 60:02d}"


def ltr(x) -> str:
    """Keep numbers / codes left-to-right inside Arabic text."""
    return f"\u2066{x}\u2069"   # LRI ... PDI (HTML dir attributes are stripped by the sanitizer)


def num(v, fmt: str) -> str:
    return ltr(format(v, fmt))


def state_name(s: str) -> str:
    return T(f"state_{s}")


def variant_name(v: str, lg: str | None = None) -> str:
    return T(f"variant_{v}", lg)


def joined(items: list[str], lg: str | None = None) -> str:
    if len(items) <= 1:
        return "".join(items)
    return T("list_sep", lg).join(items[:-1]) + T("and", lg) + items[-1]


def iso(x) -> str:
    """Unicode first-strong isolate: keeps Latin codes and signed numbers intact inside Arabic text
    (works in plain-text toasts too, unlike HTML)."""
    return f"\u2068{x}\u2069"


def cmd_message(c: dict, lg: str | None = None) -> str:
    """Human, bilingual message for one device command."""
    cmd = c["cmd"]
    if cmd == "calm_start":
        return T("msg_calm_start", lg, variant=variant_name(c["variant"], lg))
    if cmd == "calm_end":
        return T("msg_calm_end", lg, variant=variant_name(c["variant"], lg), learned_value=iso(f'{c["learned_value"]:+.2f}'))
    if cmd == "check_fit":
        return T("msg_check_fit", lg, sensors=joined([iso(x) for x in c.get("sensors", [])], lg))
    if cmd == "recovery_extend":
        rk = f"reason_{c.get('reason', '')}"
        reason = T(rk, lg) if has(rk) else c.get("reason", "")
        return T("msg_recovery_extend", lg, extra_min=iso(c["extra_min"]), reason=reason)
    if cmd == "recovery_end":
        return T("msg_recovery_end_ok" if c.get("recovered") else "msg_recovery_end_no", lg, minutes=iso(f'{c["minutes"]:g}'))
    return T(f"msg_{cmd}", lg)


def cmd_short(c: dict) -> str:
    return T(f"short_{c['cmd']}", **({"extra_min": c["extra_min"]} if "extra_min" in c else {}))


def card(label: str, value: str, sub: str = "", color: str = "#1565C0") -> str:
    return (f'<div class="nb-card" style="border-top-color:{color}">'
            f'<div class="nb-card-label">{label}</div>'
            f'<div class="nb-card-value" style="color:{color}">{value}</div>'
            f'<div class="nb-card-sub">{sub}</div></div>')


def cards_row(items: list[str], cols: int | None = None):
    n = cols or len(items)
    st.markdown(f'<div class="nb-grid" style="grid-template-columns:repeat({n},minmax(0,1fr))">'
                + "".join(items) + "</div>", unsafe_allow_html=True)


def html(s: str):
    st.markdown(s, unsafe_allow_html=True)


def fig_image(path: Path, caption_key: str):
    st.markdown(f"**{T(caption_key)}**")
    if path.exists():
        st.image(str(path), width="stretch")
    else:
        st.info(T("fig_missing"))


def plot_font() -> dict:
    big = st.session_state.get("present", False)
    return dict(family="Tajawal, 'IBM Plex Sans Arabic', Inter, 'Segoe UI', sans-serif",
                size=17 if big else 14, color="#263238")


def base_layout(fig: go.Figure, height: int, title: str | None = None, legend=True):
    big = st.session_state.get("present", False)
    fig.update_layout(
        height=int(height * (1.25 if big else 1.0)), font=plot_font(),
        margin=dict(l=60, r=60, t=85 if title else 30, b=45),
        title=dict(text=title, x=0.5 if lang() == "ar" else 0.0, xanchor="center" if lang() == "ar" else "left",
                   y=0.985, yref="container", yanchor="top") if title else None,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FAFBFC",
        showlegend=legend, legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hoverlabel=dict(font=plot_font()),
    )
    fig.update_xaxes(gridcolor="#ECEFF1", zeroline=False)
    fig.update_yaxes(gridcolor="#ECEFF1", zeroline=False)
    return fig


def show(fig: go.Figure, key: str):
    st.plotly_chart(fig, width="stretch", key=key,
                    config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


# =============================================================================
# Styling: fonts, RTL, presentation mode
# =============================================================================
def inject_css():
    rtl = lang() == "ar"
    big = st.session_state.get("present", False)
    css = """
@import url('https://fonts.googleapis.com/css2?family=Tajawal:wght@400;500;700;800&family=IBM+Plex+Sans+Arabic:wght@400;600;700&family=Inter:wght@400;600;700;800&display=swap');
:root { --nb-font: 'Tajawal','IBM Plex Sans Arabic','Inter','Segoe UI',Tahoma,sans-serif; }
html, body, .stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp button, .stApp input, .stApp textarea, .stApp [data-testid="stMarkdownContainer"],
.stApp [data-baseweb="select"] *, .stApp [data-testid="stToast"], .stApp [data-testid="stWidgetLabel"] * {
  font-family: var(--nb-font) !important;
}
.stApp code, .stApp pre, .stApp pre * { font-family: 'JetBrains Mono', ui-monospace, monospace !important; }
.stApp { background: #F4F6F9; }
.block-container { padding-top: 2.2rem; max-width: 1500px; }
h1, h2, h3 { letter-spacing: 0 !important; }
.nb-hero h1 { font-size: 2.4rem; font-weight: 800; margin: 0; line-height: 1.15; }
.nb-hero p { font-size: 1.1rem; color: #546E7A; margin: .2rem 0 0 0; }
.nb-section { font-size: 1.45rem; font-weight: 800; margin: 1.4rem 0 .6rem 0; color: #1A2733; }
.nb-panel { background: #fff; border-radius: 16px; padding: 1.1rem 1.3rem; box-shadow: 0 1px 3px rgba(16,24,40,.08);
  border: 1px solid #E6EAF0; height: 100%; }
.nb-panel p { font-size: 1.05rem; line-height: 1.75; margin: 0; }
.nb-grid { display: grid; gap: 14px; margin: .4rem 0 1rem 0; }
.nb-card { background: #fff; border-radius: 14px; padding: 14px 16px; border: 1px solid #E6EAF0;
  border-top: 5px solid #1565C0; box-shadow: 0 1px 3px rgba(16,24,40,.06); }
.nb-card-label { font-size: .95rem; color: #546E7A; font-weight: 600; min-height: 2.4em; line-height: 1.25; }
.nb-card-value { font-size: 2.1rem; font-weight: 800; line-height: 1.15; margin-top: .2rem; }
.nb-card-sub { font-size: .85rem; color: #78909C; margin-top: .15rem; }
.nb-state { border-radius: 14px; padding: 16px; color: #fff; border: 1px solid rgba(0,0,0,.05); }
.nb-state .ic { font-size: 2rem; }
.nb-state .nm { font-size: 1.5rem; font-weight: 800; }
.nb-state .cd { font-size: .8rem; opacity: .85; font-family: 'Inter', sans-serif !important; letter-spacing: .06em; }
.nb-state .ds { font-size: .95rem; margin-top: .3rem; line-height: 1.45; }
.nb-state .ac { font-size: .85rem; margin-top: .4rem; background: rgba(255,255,255,.2); border-radius: 8px; padding: 4px 8px; display: inline-block; }
.nb-badge-big { border-radius: 20px; padding: 18px 20px; color: #fff; text-align: center;
  box-shadow: 0 6px 20px rgba(0,0,0,.12); transition: background .4s; }
.nb-badge-big .lbl { font-size: .95rem; opacity: .92; font-weight: 600; }
.nb-badge-big .val { font-size: 3rem; font-weight: 800; line-height: 1.45; }
.nb-badge-big .ic { font-size: 2.4rem; line-height: 1.25; margin: .35rem 0 .1rem 0; }
.nb-badge-sm { border-radius: 14px; padding: 10px 14px; background: #fff; border: 3px solid #ccc; margin-top: 10px; }
.nb-badge-sm .lbl { font-size: .85rem; color: #607D8B; }
.nb-badge-sm .val { font-size: 1.35rem; font-weight: 800; }
.nb-chip { display: inline-block; border-radius: 999px; padding: 3px 12px; font-size: .85rem; font-weight: 700; color: #fff; }
.nb-mode { margin-top: 10px; background: #1A2733; color: #fff; border-radius: 14px; padding: 10px 14px; }
.nb-mode .lbl { font-size: .8rem; opacity: .75; }
.nb-mode .val { font-size: 1.3rem; font-weight: 800; }
.nb-mode .cd { font-family: 'Inter', sans-serif !important; font-size: .8rem; opacity: .7; letter-spacing: .06em; }
.nb-warn { margin-top: 10px; border-radius: 12px; padding: 8px 12px; background: #FFF3E0; color: #BF360C;
  border: 1px solid #FFCC80; font-weight: 600; font-size: .95rem; }
.nb-readouts { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 10px; }
.nb-readouts div { background: #fff; border: 1px solid #E6EAF0; border-radius: 12px; padding: 6px 8px; text-align: center; }
.nb-readouts b { display: block; font-size: 1.35rem; }
.nb-readouts span { font-size: .78rem; color: #607D8B; }
.nb-clock { font-family: 'Inter', sans-serif !important; font-size: 2.2rem; font-weight: 800; color: #1A2733; text-align: center; line-height: 1.2; }
.nb-clock small { font-size: .9rem; color: #78909C; font-weight: 600; display: block; }
.nb-feed-item { display: flex; gap: 14px; align-items: flex-start; background: #fff; border: 1px solid #E6EAF0;
  border-inline-start: 6px solid #999; border-radius: 12px; padding: 12px 16px; margin-bottom: 10px; }
.nb-feed-item .ic { font-size: 1.8rem; line-height: 1.2; }
.nb-feed-item .tm { font-family: 'Inter', sans-serif !important; font-weight: 800; font-size: 1.1rem; color: #37474F; min-width: 4.2em; }
.nb-feed-item .main { font-size: 1.1rem; font-weight: 700; color: #1A2733; }
.nb-feed-item .alt { font-size: .9rem; color: #78909C; margin-top: 2px; }
.nb-feed-item .raw { font-family: ui-monospace, monospace !important; font-size: .75rem; color: #90A4AE; margin-top: 4px; direction: ltr; text-align: left; }
.nb-steps { counter-reset: s; list-style: none; padding: 0; margin: 0; }
.nb-steps li { counter-increment: s; position: relative; padding-inline-start: 2.6em; margin: .55em 0; font-size: 1.02rem; line-height: 1.5; }
.nb-steps li::before { content: counter(s); position: absolute; inset-inline-start: 0; top: 0; width: 1.9em; height: 1.9em;
  border-radius: 50%; background: #1A2733; color: #fff; display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: .9em; }
.nb-honest { background: #fff; border-radius: 16px; padding: 1.2rem 1.4rem; border: 1px solid #E6EAF0; margin-bottom: 14px;
  border-inline-start: 8px solid #999; }
.nb-honest h3 { margin: 0 0 .4rem 0; font-size: 1.3rem; }
.nb-honest p { font-size: 1.08rem; line-height: 1.8; margin: 0; }
/* headband mock-up */
.nb-hb-wrap { background: #fff; border-radius: 16px; border: 1px solid #E6EAF0; padding: 6px 10px 10px 10px; text-align: center; }
.nb-hb-legend { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; font-size: .82rem; color: #455A64; }
.nb-hb-legend b { display: block; font-size: .92rem; color: #1A2733; }

/* companion phone mock-ups */
.ph-wrap { display: flex; gap: 34px; justify-content: center; flex-wrap: wrap; margin: 1.2rem 0 .4rem 0; }
.ph-col { display: flex; flex-direction: column; align-items: center; }
.ph { width: 300px; height: 620px; background: #F6F7FB; border: 11px solid #15181E; border-radius: 46px; position: relative;
  overflow: hidden; box-shadow: 0 18px 40px rgba(16,24,40,.22); display: flex; flex-direction: column; }
.ph-notch { position: absolute; top: 6px; left: 50%; transform: translateX(-50%); width: 92px; height: 24px; background: #15181E; border-radius: 14px; z-index: 2; }
.ph-status { display: flex; justify-content: space-between; padding: 8px 20px 4px 20px; font-size: 11px; font-weight: 700; color: #1A2733; font-family: 'Inter', sans-serif !important; direction: ltr; }
.ph-body { flex: 1; overflow: hidden; padding: 16px 14px 6px 14px; font-size: 13px; color: #1A2733; }
.ph-tabs { display: flex; justify-content: space-around; border-top: 1px solid #E3E7EE; background: #fff; padding: 6px 4px 12px 4px; }
.ph-tab { font-size: 10.5px; color: #90A4AE; text-align: center; display: flex; flex-direction: column; align-items: center; }
.ph-tab span { font-size: 17px; filter: grayscale(1); opacity: .6; }
.ph-tab.on { color: #C62828; font-weight: 800; }
.ph-tab.on span { filter: none; opacity: 1; }
.ph-cap { margin-top: 12px; font-weight: 800; font-size: 1.05rem; color: #37474F; }
.ph-brand { font-size: 12px; font-weight: 800; color: #C62828; letter-spacing: .04em; margin: -4px 0 4px 0; }
.ph-h1 { font-size: 19px; font-weight: 800; margin-bottom: 2px; }
.ph-sub { font-size: 12px; color: #78909C; margin-bottom: 8px; }
.ph-ring { width: 150px; height: 150px; border-radius: 50%; border: 10px solid #ccc; margin: 6px auto 10px auto; background: #fff;
  display: flex; flex-direction: column; align-items: center; justify-content: center; transition: border-color .5s; }
.ph-ring .ic { font-size: 34px; line-height: 1.2; }
.ph-ring .nm { font-size: 22px; font-weight: 800; line-height: 1.4; }
.ph-ring .lb { font-size: 11px; color: #90A4AE; }
.ph-banner { display: flex; align-items: center; gap: 10px; border-radius: 14px; padding: 8px 10px; margin-bottom: 8px; font-size: 12.5px; line-height: 1.45; }
@keyframes ph-breathe { 0%,100% { transform: scale(.6); } 40% { transform: scale(1); } }
.ph-breath { width: 30px; height: 30px; border-radius: 50%; flex: none; animation: ph-breathe 10s ease-in-out infinite; opacity: .85; }
.ph-band { border-radius: 10px; padding: 6px 10px; font-size: 12px; font-weight: 700; margin-bottom: 8px; }
.ph-band.ok { background: #E8F5E9; color: #2E7D32; }
.ph-band.bad { background: #FFF3E0; color: #E65100; }
.ph-stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-bottom: 8px; }
.ph-stats div { background: #fff; border-radius: 12px; padding: 7px 4px; text-align: center; border: 1px solid #E8EBF0; }
.ph-stats b { display: block; font-size: 18px; }
.ph-stats span { font-size: 10.5px; color: #78909C; }
.ph-card { background: #fff; border-radius: 14px; padding: 9px 11px; border: 1px solid #E8EBF0; margin-bottom: 8px; }
.ph-lbl { font-size: 11.5px; color: #78909C; font-weight: 700; margin-bottom: 4px; }
.ph-note { background: #fff; border-radius: 14px; padding: 8px 10px; margin: 7px 0; border: 1px solid #E8EBF0; border-inline-start: 5px solid #999; }
.ph-note.new { box-shadow: 0 0 0 2px #FFCDD2; }
.ph-note-h { display: flex; justify-content: space-between; gap: 6px; font-size: 12px; }
.ph-time { color: #90A4AE; font-family: 'Inter', sans-serif !important; font-size: 11px; }
.ph-note-b { font-size: 12px; color: #455A64; margin-top: 3px; line-height: 1.45; }
.ph-badge { background: #C62828; color: #fff; border-radius: 999px; font-size: 12px; padding: 1px 8px; vertical-align: middle; }
.ph-empty { text-align: center; color: #90A4AE; margin-top: 120px; font-size: 14px; line-height: 2; }
.ph-more { text-align: center; color: #90A4AE; font-size: 12px; }
.ph-donut-row { display: flex; align-items: center; gap: 12px; }
.ph-donut { width: 96px; height: 96px; border-radius: 50%; flex: none; display: flex; align-items: center; justify-content: center; }
.ph-donut div { width: 56px; height: 56px; border-radius: 50%; background: #fff; }
.ph-legend { flex: 1; font-size: 12px; }
.ph-legend div { display: flex; align-items: center; gap: 6px; margin: 3px 0; }
.ph-legend i { width: 10px; height: 10px; border-radius: 3px; display: inline-block; flex: none; }
.ph-legend b { margin-inline-start: auto; }
.ph-best { font-size: 15px; font-weight: 800; color: #1565C0; margin-bottom: 4px; }
.ph-row { display: flex; justify-content: space-between; gap: 8px; font-size: 12px; padding: 2px 0; }
/* charts, images, sliders and code stay left-to-right in both languages */
[data-testid="stPlotlyChart"], .stPlotlyChart, [data-testid="stImage"], [data-testid="stSlider"],
.stCode, [data-testid="stCode"], .nb-ltr { direction: ltr !important; }
[data-testid="stToast"] { font-size: 1.05rem; }
div[data-testid="stSegmentedControl"] button p, [data-testid="stButtonGroup"] button p { font-size: 1rem; font-weight: 600; }
"""
    if rtl:
        css += """
/* RTL only for the content. The outer frame / sidebar section stay LTR, otherwise the
   collapsed sidebar slides the wrong way and leaves a strip of letters on the page. */
[data-testid="stMain"], [data-testid="stSidebarUserContent"] { direction: rtl; }
.stApp [data-testid="stMarkdownContainer"], .stApp h1, .stApp h2, .stApp h3, .stApp label, .stApp p, .stApp li { text-align: right; }
.stApp [data-testid="stMarkdownContainer"] ul, .stApp [data-testid="stMarkdownContainer"] ol { padding-right: 1.4em; padding-left: 0; }
.nb-feed-item .raw { text-align: left; }
.nb-hero h1, .nb-section { line-height: 1.4; }
[data-testid="stToast"] { direction: rtl; text-align: right; }
"""
    if big:
        css += """
html { font-size: 19px; }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"],
[data-testid="stSidebarCollapseButton"] { display: none !important; }
header[data-testid="stHeader"] { display: none !important; }
.block-container { padding-top: 1rem; max-width: 100% !important; padding-left: 2.2rem; padding-right: 2.2rem; }
.nb-hero h1 { font-size: 2.9rem; }
.nb-card-value { font-size: 2.6rem; }
.nb-badge-big .val { font-size: 3.6rem; }
"""
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# =============================================================================
# Header, navigation, sidebar
# =============================================================================
def init_state():
    ss = st.session_state
    if ss.get("_init"):
        return
    q = st.query_params
    ss["lang"] = q.get("lang", "ar") if q.get("lang", "ar") in ("ar", "en") else "ar"
    ss["present"] = q.get("present", "0") in ("1", "true", "yes")
    page = q.get("page", "overview")
    ss["page"] = page if page in PAGES else "overview"
    try:
        ss["play_t"] = float(q.get("t", "0"))
    except ValueError:
        ss["play_t"] = 0.0
    ss["playing"] = q.get("play", "0") == "1"
    ss["speed"] = int(q.get("speed", "10")) if q.get("speed", "10").isdigit() and int(q.get("speed", "10")) in SPEEDS else 10
    ss["last_tick"] = time.time()
    ss["_init"] = True


def header():
    c1, c2, c3 = st.columns([4.6, 2.0, 1.5], vertical_alignment="center")
    with c1:
        html(f'<div class="nb-hero"><h1>🧠 {T("app_title")}</h1><p>{T("app_tagline")}</p></div>')
    with c2:
        st.segmented_control(T("lang_label"), options=["ar", "en"], key="lang",
                             format_func=lambda x: {"ar": "عربي · AR", "en": "EN · English"}[x],
                             selection_mode="single", required=True, label_visibility="collapsed")
    with c3:
        st.toggle(T("present_label"), key="present", help=T("present_help"))
    st.segmented_control(T("nav_label"), options=PAGES, key="page", format_func=lambda p: T(PAGE_KEYS[p]),
                         selection_mode="single", required=True, label_visibility="collapsed")


def sidebar(sim: dict, real_live: bool):
    log = sim["log"]
    with st.sidebar:
        st.markdown(f"### 🧠 {T('app_title')}")
        st.markdown(f"**{T('sb_about')}**")
        st.markdown(T("sb_about_body"))
        st.markdown(f"**{T('sb_sources')}**")
        st.markdown("• " + T("sb_sim", n=len(log), step=nb.STEP_S, minutes=float(log.t.iloc[-1]) / 60))
        st.markdown("• " + T("sb_real_live" if real_live else "sb_real_file"))
        st.markdown(f"**{T('sb_run')}**")
        st.code("streamlit run app.py", language="bash")
        st.caption(T("sb_tip"))


# =============================================================================
# Page 1: Overview
# =============================================================================
def page_overview(sim: dict, summary: dict, real: dict):
    c1, c2 = st.columns(2)
    with c1:
        html(f'<div class="nb-panel"><div class="nb-section" style="margin-top:0">❗ {T("ov_problem_t")}</div>'
             f'<p>{T("ov_problem")}</p></div>')
    with c2:
        html(f'<div class="nb-panel"><div class="nb-section" style="margin-top:0">💡 {T("ov_solution_t")}</div>'
             f'<p style="font-size:1.2rem;font-weight:600">{T("ov_solution", step=nb.STEP_S)}</p></div>')

    html(f'<div class="nb-section">{T("ov_states_t")}</div>')
    items = []
    for s in STATES:
        items.append(f'<div class="nb-state" style="background:{STATE_COLORS[s]};color:{STATE_TEXT[s]}">'
                     f'<div class="ic">{STATE_ICONS[s]}</div><div class="nm">{state_name(s)}</div>'
                     f'<div class="cd">{s}</div><div class="ds">{T("state_desc_" + s)}</div>'
                     f'<div class="ac">{T("state_action_" + s)}</div></div>')
    cards_row(items)

    html(f'<div class="nb-section">{T("ov_numbers_t")}</div>')
    ev, sq, slip = summary["events"], summary["signal_quality"], summary["_slip"]
    lv = summary["learned_intervention_values"]
    best = max(lv, key=lv.get)
    eps = ev["stress_episodes"]
    det = sum(e["detected"] for e in eps)
    delays = joined([ltr(f'{e["delay_s"]} {T("unit_s")}') for e in eps if e["detected"]])
    minutes = float(sim["log"].t.iloc[-1]) / 60
    row1 = [
        card(T("m_hr_err"), ltr(f'{real.get("hr_mae_bpm", "–")}') + f' <small>{T("unit_bpm")}</small>',
             T("m_hr_err_sub"), "#7E57C2"),
        card(T("m_stress"), ltr(f"{det}/{len(eps)}"), T("m_stress_sub", delays=delays), STATE_COLORS["STRESS"]),
        card(T("m_wander"), ltr(f'{ev["mind_wandering_detected_after_s"]} {T("unit_s")}'),
             T("m_wander_sub", n=ev["nudges_during_wandering"]), STATE_COLORS["DISTRACTED"]),
        card(T("m_false_calm"), ltr(ev["calm_sessions_outside_stress_windows"]), T("m_false_calm_sub"),
             STATE_COLORS["CALM"]),
    ]
    row2 = [
        card(T("m_slip"), ltr(f'{slip["without_sqi"]["windows_labelled_stress"]} → '
                              f'{slip["with_sqi"]["windows_labelled_stress"]}'), T("m_slip_sub"), "#E65100"),
        card(T("m_sqi"), ltr(f'{sq["mean_sqi"]:.2f}'), T("m_sqi_sub", frac=sq["fraction_of_windows_below_threshold"]),
             "#00838F"),
        card(T("m_cmds"), ltr(summary["device_commands"]), T("m_cmds_sub", minutes=minutes), "#37474F"),
        card(T("m_best"), f'<span style="font-size:.62em;line-height:1.3;display:block">{variant_name(best)}</span>', T("m_best_sub", v=lv[best]), STATE_COLORS["FOCUSED"]),
    ]
    cards_row(row1)
    cards_row(row2)
    st.caption(T("ov_numbers_src"))

    c1, c2 = st.columns([1, 1.6])
    with c1:
        html(f'<div class="nb-section">{T("ov_how_t")}</div>')
        steps = [T("ov_step1", mains=nb.MAINS_HZ), T("ov_step2"), T("ov_step3", calib=nb.CALIB_S / 60),
                 T("ov_step4", sqi_min=nb.SQI_MIN), T("ov_step5", step=nb.STEP_S), T("ov_step6")]
        html('<div class="nb-panel"><ol class="nb-steps">' + "".join(f"<li>{s}</li>" for s in steps) + "</ol></div>")
    with c2:
        html(f'<div class="nb-section">{T("ov_arch_t")}</div>')
        if ARCH_IMG.exists():
            st.image(str(ARCH_IMG), width="stretch")
        else:
            st.info(T("ov_arch_missing"))


# =============================================================================
# Page 2: Live session
# =============================================================================
def calib_done_t(cmds: list[dict]) -> float:
    return next((c["t"] for c in cmds if c["cmd"] == "calibration_done"), 0.0)


def device_state(cmds: list[dict], t: float) -> dict:
    """LED, vibration, audio and mode of the headband at time t, from the command stream."""
    led, mode, haptic, audio = "off", "CALIBRATION", "none", "none"
    calm_variant, last_haptic = None, None
    for c in cmds:
        if c["t"] > t:
            break
        cmd = c["cmd"]
        if "led" in c:
            led = c["led"]
        if cmd == "calibration_done":
            mode = "MONITOR"
        elif cmd == "calm_start":
            mode, calm_variant = "CALM_SESSION", c["variant"]
            audio = "guide" if c.get("audio") else "none"
        elif cmd == "calm_end":
            mode, audio = "MONITOR", "none"
        elif cmd == "recovery_start":
            mode, audio = "RECOVERY", c.get("audio", "none")
        elif cmd == "recovery_end":
            mode, audio = "MONITOR", "none"
        if cmd in ("focus_nudge", "check_fit"):
            last_haptic = c
    if mode in ("CALM_SESSION", "RECOVERY"):
        haptic = "breath_6bpm"
    if last_haptic is not None and t - last_haptic["t"] <= 4.0:
        haptic = last_haptic["haptic"]
    return {"led": led, "mode": mode, "haptic": haptic, "audio": audio, "variant": calm_variant}


def headband_svg(dev: dict, q7: float, q8: float, qp: float) -> str:
    led_c = LED_COLORS.get(dev["led"], "#3A3F47")
    led_on = dev["led"] != "off"
    good, bad = STATE_COLORS["CALM"], STATE_COLORS["STRESS"]
    e7 = good if q7 >= nb.SQI_MIN else bad
    e8 = good if q8 >= nb.SQI_MIN else bad
    ep = good if qp >= nb.SQI_MIN else bad
    ring = {"breath_6bpm": "breathe", "single_soft_pulse": "single", "double_pulse": "double"}.get(dev["haptic"], "")
    rings = ""
    if ring:
        rings = (f'<circle class="nb-ring {ring}" cx="80" cy="118" r="16" fill="none" stroke="#5C6BC0" stroke-width="4"/>'
                 f'<circle class="nb-ring {ring}" cx="240" cy="118" r="16" fill="none" stroke="#5C6BC0" stroke-width="4"/>')
    speaker = ""
    if dev["audio"] != "none":
        speaker = ('<g transform="translate(272,30)"><path d="M0 10 h8 l10 -9 v30 l-10 -9 h-8 z" fill="#37474F"/>'
                   '<path class="nb-wave1" d="M23 6 q6 10 0 20" stroke="#37474F" stroke-width="3" fill="none"/>'
                   '<path class="nb-wave2" d="M29 1 q10 15 0 30" stroke="#37474F" stroke-width="3" fill="none"/></g>')
    glow = (f'<circle class="nb-led on" cx="160" cy="56" r="26" fill="{led_c}" opacity=".45" filter="url(#blur)"/>'
            if led_on else "")
    return f"""
<svg viewBox="0 0 320 175" width="640" height="350" xmlns="http://www.w3.org/2000/svg">
 <style>{SVG_ANIM}</style>
 <defs><filter id="blur"><feGaussianBlur stdDeviation="6"/></filter>
  <linearGradient id="band" x1="0" x2="1"><stop offset="0" stop-color="#263238"/><stop offset=".5" stop-color="#455A64"/><stop offset="1" stop-color="#263238"/></linearGradient></defs>
 <path d="M30 140 C 40 30, 280 30, 290 140" stroke="url(#band)" stroke-width="30" fill="none" stroke-linecap="round"/>
 {rings}
 <circle cx="80" cy="118" r="9" fill="#5C6BC0" opacity=".9"/><circle cx="240" cy="118" r="9" fill="#5C6BC0" opacity=".9"/>
 <circle cx="118" cy="66" r="10" fill="{e7}" stroke="#fff" stroke-width="2.5"/>
 <circle cx="202" cy="66" r="10" fill="{e8}" stroke="#fff" stroke-width="2.5"/>
 <rect x="268" y="112" width="20" height="14" rx="4" fill="{ep}" stroke="#fff" stroke-width="2"/>
 <text x="118" y="100" font-size="12" text-anchor="middle" fill="#37474F" font-family="Inter" font-weight="700">AF7</text>
 <text x="202" y="100" font-size="12" text-anchor="middle" fill="#37474F" font-family="Inter" font-weight="700">AF8</text>
 <text x="278" y="160" font-size="11" text-anchor="middle" fill="#37474F" font-family="Inter" font-weight="700">PPG</text>
 {glow}
 <circle cx="160" cy="56" r="12" fill="{led_c}" stroke="#fff" stroke-width="3"/>
 {speaker}
</svg>"""


def svg_img(svg: str, style: str = "width:100%;max-height:260px") -> str:
    """Embed an SVG as an image (keeps its own animations, and is not touched by the markdown sanitizer)."""
    import base64
    data = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<img src="data:image/svg+xml;base64,{data}" style="{style}" alt=""/>'


def strip_figure(log: pd.DataFrame, t_end: float, upto: float) -> go.Figure:
    order = STATES + ["CALIB"]
    idx = {s: i for i, s in enumerate(order)}
    cols = [STATE_COLORS[s] for s in STATES] + [CALIB_COLOR]
    n = len(order)
    scale = []
    for i, c in enumerate(cols):
        scale += [[i / n, c], [(i + 1) / n, c]]
    vis = log[log.t <= upto]
    x = vis.t.to_numpy() / 60
    z = [[idx.get(s, idx["CALIB"]) for s in vis.truth], [idx.get(s, idx["CALIB"]) for s in vis.state]]
    names = [[state_name(s) for s in vis.truth], [state_name(s) for s in vis.state]]
    fig = go.Figure(go.Heatmap(x=x, y=[T("strip_truth"), T("strip_detected")], z=z, zmin=-0.5, zmax=n - 0.5,
                               colorscale=scale, showscale=False, customdata=names,
                               hovertemplate="%{x:.1f} min · %{customdata}<extra></extra>", xgap=0))
    base_layout(fig, 130, legend=False)
    fig.update_layout(margin=dict(l=90, r=60, t=10, b=30))
    fig.update_xaxes(range=[0, t_end / 60], showgrid=False)
    return fig


def add_now(fig: go.Figure, x: float, rows: int = 1):
    fig.add_vline(x=x, line=dict(color="#1A2733", width=2, dash="dot"))


def bridge_gaps(df: pd.DataFrame, cols=("alpha", "beta", "tbr", "hr", "rmssd", "stress_score"), limit=3) -> pd.DataFrame:
    """Display only: join lines across <= `limit` missing windows (longer gaps stay visible)."""
    df = df.copy()
    for c in cols:
        if c in df:
            df[c] = df[c].interpolate(limit=limit, limit_area="inside")
    return df


def live_figures(log: pd.DataFrame, cmds: list[dict], t_end: float, upto: float):
    vis = bridge_gaps(log[log.t <= upto])
    x = vis.t.to_numpy() / 60
    xr = [0, t_end / 60]
    nowx = upto / 60
    # EEG
    f1 = make_subplots(specs=[[{"secondary_y": True}]])
    f1.add_scatter(x=x, y=vis.get("alpha"), name=T("alpha"), line=dict(color="#43A047", width=2.2))
    f1.add_scatter(x=x, y=vis.get("beta"), name=T("beta"), line=dict(color="#E53935", width=2.2))
    f1.add_scatter(x=x, y=vis.get("tbr"), name=T("tbr"), line=dict(color="#FFB300", width=2.2), secondary_y=True)
    base_layout(f1, 300, T("ch_eeg_t"))
    f1.update_xaxes(range=xr, title_text=T("minutes_axis"))
    f1.update_yaxes(title_text=T("rel_power"), secondary_y=False)
    f1.update_yaxes(title_text=T("tbr"), secondary_y=True, showgrid=False)
    add_now(f1, nowx)
    # heart
    f2 = make_subplots(specs=[[{"secondary_y": True}]])
    f2.add_scatter(x=x, y=vis.get("hr"), name=T("hr"), line=dict(color="#C62828", width=2.2))
    f2.add_scatter(x=x, y=vis.get("rmssd"), name=T("rmssd"), line=dict(color="#6A1B9A", width=2.2), secondary_y=True)
    base_layout(f2, 300, T("ch_heart_t"))
    f2.update_xaxes(range=xr, title_text=T("minutes_axis"))
    f2.update_yaxes(title_text="bpm", secondary_y=False)
    f2.update_yaxes(title_text="ms", secondary_y=True, showgrid=False)
    add_now(f2, nowx)
    # stress + commands
    f3 = go.Figure()
    y = vis.get("stress_score")
    f3.add_scatter(x=x, y=y, name=T("stress_score"), line=dict(color="#1A2733", width=2.4))
    ymax = float(np.nanmax(log["stress_score"])) if "stress_score" in log else 1.0
    ymin = float(np.nanmin(log["stress_score"])) if "stress_score" in log else 0.0
    for i, c in enumerate([c for c in cmds if c["t"] <= upto]):
        col = CMD_STYLE.get(c["cmd"], ("", "#777", ""))[1]
        f3.add_vline(x=c["t"] / 60, line=dict(color=col, width=2))
        f3.add_annotation(x=c["t"] / 60, y=ymax + (ymax - ymin) * (0.05 + 0.1 * (i % 3)), text=cmd_short(c),
                          showarrow=False, textangle=0, font=dict(color=col, size=plot_font()["size"] - 3),
                          bgcolor="rgba(255,255,255,.85)")
    base_layout(f3, 330, T("ch_stress_t"))
    f3.update_xaxes(range=xr, title_text=T("minutes_axis"))
    f3.update_yaxes(range=[ymin - 0.3, ymax + (ymax - ymin) * 0.36], title_text="z")
    add_now(f3, nowx)
    return f1, f2, f3


def gauges_figure(row: pd.Series) -> go.Figure:
    vals = [("AF7", row.get("sqi_af7")), ("AF8", row.get("sqi_af8")), ("PPG", row.get("sqi_ppg")),
            (T("sqi_overall"), row.get("sqi"))]
    fig = make_subplots(rows=2, cols=2, specs=[[{"type": "indicator"}] * 2] * 2, vertical_spacing=0.18)
    for i, (name, v) in enumerate(vals):
        v = float(v) if v is not None and not pd.isna(v) else 0.0
        col = STATE_COLORS["STRESS"] if v < nb.SQI_MIN else STATE_COLORS["CALM"]
        fig.add_trace(go.Indicator(
            mode="gauge+number", value=v, number=dict(valueformat=".2f", font=dict(color=col, size=26)),
            title=dict(text=f"<b>{name}</b>", font=dict(size=plot_font()["size"])),
            gauge=dict(axis=dict(range=[0, 1], tickvals=[0, nb.SQI_MIN, 1], tickfont=dict(size=11)),
                       bar=dict(color=col, thickness=0.75), bgcolor="#ECEFF1", borderwidth=0,
                       threshold=dict(line=dict(color="#1A2733", width=3), thickness=0.9, value=nb.SQI_MIN))),
            row=i // 2 + 1, col=i % 2 + 1)
    base_layout(fig, 330, legend=False)
    fig.update_layout(margin=dict(l=25, r=25, t=40, b=5), plot_bgcolor="rgba(0,0,0,0)")
    return fig


def fire_toasts(cmds: list[dict], t0: float, t1: float):
    for c in cmds:
        if t0 < c["t"] <= t1:
            icon = CMD_STYLE.get(c["cmd"], ("ℹ️",))[0]
            st.toast(f"**{mmss(c['t'])}** · {cmd_message(c)}", icon=icon)


def replay(sim: dict, body):
    """Shared replay clock (play / pause / speed / time slider) for the Live and Phone-app pages.
    `body(row, cur)` draws the page content for the current window."""
    log, cmds = sim["log"], sim["commands"]
    ss = st.session_state
    t_start, t_end = float(log.t.iloc[0]), float(log.t.iloc[-1])
    times = log.t.to_numpy()
    ss["play_t"] = float(np.clip(ss.get("play_t", t_start), t_start, t_end))
    if ss.get("speed") not in SPEEDS:          # widget state is dropped while another page is shown
        ss["speed"] = ss.get("_speed", 10)

    def on_slider():
        ss["play_t"] = float(ss["live_slider"])
        ss["last_tick"] = time.time()

    @st.fragment(run_every=TICK_S if ss.get("playing") else None)
    def frag():
        if ss.get("playing"):
            now = time.time()
            dt = min(now - ss.get("last_tick", now), 3 * TICK_S)
            ss["last_tick"] = now
            new_t = min(ss["play_t"] + dt * ss["speed"], t_end)
            fire_toasts(cmds, ss["play_t"], new_t)
            ss["play_t"] = new_t
            if new_t >= t_end:
                ss["playing"] = False
                st.toast(T("end_reached"), icon="🏁")
                st.rerun()
        k = int(np.clip(np.searchsorted(times, ss["play_t"], side="right") - 1, 0, len(times) - 1))
        row = log.iloc[k]
        cur = float(row.t)

        c1, c2, c3, c4 = st.columns([1.1, 1.1, 3, 1.4], vertical_alignment="center")
        with c1:
            if st.button(("⏸ " + T("pause")) if ss.get("playing") else ("▶ " + T("play")),
                         type="primary", width="stretch", key="btn_play"):
                if not ss.get("playing") and ss["play_t"] >= t_end:
                    ss["play_t"] = t_start
                ss["playing"] = not ss.get("playing")
                ss["last_tick"] = time.time()
                st.rerun()
        with c2:
            if st.button("⏮ " + T("restart"), width="stretch", key="btn_restart"):
                ss["play_t"] = t_start
                ss["last_tick"] = time.time()
                st.rerun(scope="fragment")
        with c3:
            st.select_slider(T("speed"), options=SPEEDS, key="speed", format_func=lambda v: f"{v}x",
                             help=T("speed_help", step=nb.STEP_S, fast=(t_end - t_start) / max(SPEEDS)))
            ss["_speed"] = ss["speed"]
        with c4:
            html(f'<div class="nb-clock nb-ltr">{mmss(cur)}<small>/ {mmss(t_end)}</small></div>')
        ss["live_slider"] = cur
        st.select_slider(T("time"), options=list(times), key="live_slider", format_func=mmss,
                         on_change=on_slider, help=T("time_help"), label_visibility="collapsed")
        body(row, cur)

    frag()


def page_live(sim: dict):
    log, cmds = sim["log"], sim["commands"]
    t_end = float(log.t.iloc[-1])
    t_calib = calib_done_t(cmds)
    html(f'<div class="nb-section" style="margin-top:.4rem">{T("live_t")}</div>')
    st.caption(T("live_intro", minutes=t_end / 60))

    def body(row, cur):
        # ---- state, headband, SQI ------------------------------------------
        dev = device_state(cmds, cur)
        mode = "CALIBRATION" if cur < t_calib else dev["mode"]
        det = "CALIB" if (row.state == "CALIB" or cur < t_calib) else row.state
        truth = row.truth
        a, b, c = st.columns([1.15, 1.1, 1.1])
        with a:
            colr = STATE_COLORS.get(det, CALIB_COLOR)
            html(f'<div class="nb-badge-big" style="background:{colr};color:{STATE_TEXT[det]}"><div class="lbl">{T("now_state")}</div>'
                 f'<div class="ic">{STATE_ICONS[det]}</div><div class="val">{state_name(det)}</div>'
                 f'<div class="lbl nb-ltr" style="font-family:Inter">{det}</div></div>')
            same = det == truth
            chip = (f'<span class="nb-chip" style="background:{STATE_COLORS["CALM"] if same else "#90A4AE"}">'
                    f'{T("match") if same else T("nomatch")}</span>') if det != "CALIB" else ""
            html(f'<div class="nb-badge-sm" style="border-color:{STATE_COLORS[truth]}" title="{T("true_state_help")}">'
                 f'<div class="lbl">{T("true_state")}</div>'
                 f'<div class="val" style="color:{STATE_COLORS[truth]}">{STATE_ICONS[truth]} {state_name(truth)} {chip}</div></div>')
            html(f'<div class="nb-mode"><div class="lbl">{T("mode_label")}</div>'
                 f'<div class="val">{MODE_ICONS[mode]} {T("mode_" + mode)}</div><div class="cd">{mode}</div></div>')
            if cur > t_calib and not bool(row.get("valid", True)):
                html(f'<div class="nb-warn">⛔ {T("no_decision")}</div>')
            elif int(row.get("channels_used", 2)) < 2:
                ch = "AF8" if row.sqi_af8 < row.sqi_af7 else "AF7"
                html(f'<div class="nb-warn">🔌 {T("dropped", ch=ch)}</div>')
            fmt = lambda v, d: "–" if v is None or pd.isna(v) else f"{v:.{d}f}"
            html('<div class="nb-readouts nb-ltr">'
                 f'<div><b>{fmt(row.get("hr"), 0)}</b><span>{T("readout_hr")} · bpm</span></div>'
                 f'<div><b>{fmt(row.get("rmssd"), 0)}</b><span>{T("readout_rmssd")} · ms</span></div>'
                 f'<div><b>{fmt(row.get("stress_score"), 2)}</b><span>{T("readout_score")}</span></div></div>')
        with b:
            aud = {"none": T("aud_none"), "guide": T("aud_guide")}.get(dev["audio"]) or T("aud_" + dev["audio"])
            html(f'<div class="nb-hb-wrap"><div style="font-weight:800;font-size:1.1rem;margin-top:4px">'
                 f'{T("headband_t")}</div>{svg_img(headband_svg(dev, row.sqi_af7, row.sqi_af8, row.sqi_ppg))}'
                 f'<div class="nb-hb-legend">'
                 f'<div>💡 {T("led")}<b>{T("led_" + dev["led"])}</b></div>'
                 f'<div>📳 {T("haptic")}<b>{T("hap_" + dev["haptic"])}</b></div>'
                 f'<div>🔊 {T("audio")}<b>{aud}</b></div></div></div>')
        with c:
            html(f'<div style="font-weight:800;font-size:1.1rem;text-align:center">{T("sqi_gauges_t")}</div>')
            show(gauges_figure(row), "g_sqi")
            st.caption(T("gauge_help", sqi_min=nb.SQI_MIN))

        # ---- charts ----------------------------------------------------------
        html(f'<div style="font-weight:800;font-size:1.1rem;margin-top:1.2rem">{T("strip_t")}</div>')
        show(strip_figure(log, t_end, cur), "g_strip")
        f1, f2, f3 = live_figures(log, cmds, t_end, cur)
        d1, d2 = st.columns(2)
        with d1:
            show(f1, "g_eeg")
        with d2:
            show(f2, "g_heart")
        show(f3, "g_stress")


    replay(sim, body)


# =============================================================================
# Page 2b: Companion phone app (concept), driven by the same replay clock
# =============================================================================
def sparkline_svg(values, color: str, ref: float | None = None) -> str:
    v = np.asarray([x for x in values if x is not None and not pd.isna(x)], float)
    w, h, pad = 240, 64, 4
    if len(v) < 2:
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}"></svg>'
    lo, hi = float(min(v.min(), 0)), float(max(v.max(), 1))
    xs = np.linspace(pad, w - pad, len(v))
    ys = h - pad - (v - lo) / (hi - lo) * (h - 2 * pad)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    area = f"{pad},{h - pad} " + pts + f" {w - pad},{h - pad}"
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w * 2}" height="{h * 2}">'
            f'<polygon points="{area}" fill="{color}" opacity=".15"/>'
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.5" stroke-linejoin="round"/>'
            f'<circle cx="{xs[-1]:.1f}" cy="{ys[-1]:.1f}" r="4" fill="{color}"/></svg>')


def phone(screen_key: str, active: int, inner: str, clock: str) -> str:
    tabs = [("🏠", "scr_home"), ("🔔", "scr_alerts"), ("📊", "scr_report")]
    tabbar = "".join(f'<div class="ph-tab{" on" if i == active else ""}"><span>{ic}</span>{T(k)}</div>'
                     for i, (ic, k) in enumerate(tabs))
    return (f'<div class="ph-col"><div class="ph"><div class="ph-notch"></div>'
            f'<div class="ph-status"><span>{ltr(clock)}</span><span></span><span>📶</span></div>'
            f'<div class="ph-body"><div class="ph-brand">👁️ {T("brand_short")}</div>{inner}</div><div class="ph-tabs">{tabbar}</div></div>'
            f'<div class="ph-cap">{T(screen_key)}</div></div>')


def phone_home(log, cmds, row, cur, t_calib) -> str:
    dev = device_state(cmds, cur)
    mode = "CALIBRATION" if cur < t_calib else dev["mode"]
    det = "CALIB" if (row.state == "CALIB" or cur < t_calib) else row.state
    col = STATE_COLORS.get(det, CALIB_COLOR)
    seen = log[(log.t <= cur) & (log.t >= t_calib)]
    focus_min = (seen.state == "FOCUSED").sum() * nb.STEP_S / 60
    fmt = lambda v, d: "–" if v is None or pd.isna(v) else f"{v:.{d}f}"
    last = lambda k: (log.loc[log.t <= cur, k].dropna().iloc[-1]
                      if k in log and log.loc[log.t <= cur, k].notna().any() else None)  # last valid reading
    ok = float(row.sqi) >= nb.SQI_MIN
    band = (f'<div class="ph-band ok">📶 {T("ph_band_ok")}</div>' if ok
            else f'<div class="ph-band bad">⚠️ {T("ph_band_bad")}</div>')
    if mode == "CALIBRATION":
        banner = f'<div class="ph-banner" style="background:#ECEFF1">🧭 {T("ph_calibrating")}</div>'
    elif mode in ("CALM_SESSION", "RECOVERY"):
        bc = STATE_COLORS["CALM"] if mode == "CALM_SESSION" else "#8E6ACB"
        banner = (f'<div class="ph-banner" style="background:{bc}22;color:#1A2733">'
                  f'<div class="ph-breath" style="background:{bc}"></div>'
                  f'<div><b>{MODE_ICONS[mode]} {T("mode_" + mode)}</b><br>{T("ph_breathe")}</div></div>')
    else:
        banner = ""
    recent = log[(log.t <= cur) & (log.t > cur - 300)]
    spark = svg_img(sparkline_svg(recent.get("stress_score", pd.Series(dtype=float)).tolist(), col),
                    "width:100%;height:64px")
    return (f'<div class="ph-h1">{T("ph_hello")}</div><div class="ph-sub">{ltr(mmss(cur))}</div>'
            f'<div class="ph-ring" style="border-color:{col}"><div class="ic">{STATE_ICONS[det]}</div>'
            f'<div class="nm" style="color:{col if det != "DISTRACTED" else "#B8860B"}">{state_name(det)}</div>'
            f'<div class="lb">{T("ph_now")}</div></div>'
            f'{banner}{band}'
            f'<div class="ph-stats">'
            f'<div><b>{ltr(fmt(last("hr"), 0))}</b><span>{T("unit_bpm")}</span></div>'
            f'<div><b>{ltr(fmt(last("rmssd"), 0))}</b><span>HRV · ms</span></div>'
            f'<div><b>{ltr(f"{focus_min:.0f}")}</b><span>{T("unit_min")} {T("ph_focus_min")}</span></div></div>'
            f'<div class="ph-card"><div class="ph-lbl">{T("ph_stress_trend")}</div>{spark}</div>')


def phone_alerts(cmds, cur) -> str:
    done = [c for c in cmds if c["t"] <= cur][::-1]
    if not done:
        return f'<div class="ph-h1">{T("scr_alerts")}</div><div class="ph-empty">🔕<br>{T("ph_no_alerts")}</div>'
    items = []
    for i, c in enumerate(done[:6]):
        icon, color, _ = CMD_STYLE.get(c["cmd"], ("ℹ️", "#777", "info"))
        items.append(f'<div class="ph-note{" new" if i == 0 and cur - c["t"] <= 20 else ""}" style="border-inline-start-color:{color}">'
                     f'<div class="ph-note-h"><span>{icon} <b>{T("cmd_" + c["cmd"])}</b></span>'
                     f'<span class="ph-time">{ltr(mmss(c["t"]))}</span></div>'
                     f'<div class="ph-note-b">{cmd_message(c)}</div></div>')
    more = (f'<div class="ph-more">+{ltr(len(done) - 6)}</div>' if len(done) > 6 else "")
    return f'<div class="ph-h1">{T("scr_alerts")} <span class="ph-badge">{ltr(len(done))}</span></div>' + "".join(items) + more


def phone_report(log, cmds, cur, t_calib) -> str:
    seen = log[(log.t <= cur) & (log.t >= t_calib) & log.state.isin(STATES)]
    n = len(seen)
    mins = {s: (seen.state == s).sum() * nb.STEP_S / 60 for s in STATES}
    if n:
        acc, stops = 0.0, []
        for s in STATES:
            f = (seen.state == s).sum() / n * 100
            stops.append(f"{STATE_COLORS[s]} {acc:.1f}% {acc + f:.1f}%")
            acc += f
        donut_bg = "conic-gradient(" + ", ".join(stops) + ")"
    else:
        donut_bg = "#ECEFF1"
    legend = "".join(f'<div><i style="background:{STATE_COLORS[s]}"></i>{state_name(s)}'
                     f'<b>{ltr(f"{mins[s]:.1f}")}</b></div>' for s in STATES)
    done = [c for c in cmds if c["t"] <= cur]
    cnt = lambda k: sum(c["cmd"] == k for c in done)
    learned = {}
    for c in done:
        if c["cmd"] == "calm_end":
            learned[c["variant"]] = c["learned_value"]
    if learned:
        best = max(learned, key=learned.get)
        learn_html = (f'<div class="ph-best">🏆 {variant_name(best)}</div>'
                      + "".join(f'<div class="ph-row"><span>{variant_name(a)}</span><b>{num(v, "+.2f")}</b></div>'
                                for a, v in learned.items()))
    else:
        learn_html = f'<div class="ph-sub">{T("ph_learning")}</div>'
    if cnt("recovery_end"):
        rec = T("ph_rec_done")
    elif cnt("recovery_start"):
        rec = T("ph_rec_running") + (f" · +{ltr(2 * cnt('recovery_extend'))} {T('unit_min')}" if cnt("recovery_extend") else "")
    else:
        rec = T("ph_rec_wait")
    return (f'<div class="ph-h1">{T("ph_report_t")}</div>'
            f'<div class="ph-card"><div class="ph-lbl">{T("ph_time_in_state")} ({T("unit_min")})</div>'
            f'<div class="ph-donut-row"><div class="ph-donut" style="background:{donut_bg}"><div></div></div>'
            f'<div class="ph-legend">{legend}</div></div></div>'
            f'<div class="ph-stats">'
            f'<div><b>{ltr(cnt("calm_start"))}</b><span>{T("ph_calm_sessions")}</span></div>'
            f'<div><b>{ltr(cnt("focus_nudge"))}</b><span>{T("ph_nudges")}</span></div>'
            f'<div><b>{ltr(cnt("check_fit"))}</b><span>{T("ph_fit")}</span></div></div>'
            f'<div class="ph-card"><div class="ph-lbl">{T("ph_learned")}</div>{learn_html}</div>'
            f'<div class="ph-card"><div class="ph-lbl">🌙 {T("ph_recovery_t")}</div><div class="ph-row"><span>{rec}</span></div></div>')


def page_app(sim: dict):
    log, cmds = sim["log"], sim["commands"]
    t_calib = calib_done_t(cmds)
    html(f'<div class="nb-section" style="margin-top:.4rem">📱 {T("app_t")}</div>')
    st.caption(T("app_intro"))

    def body(row, cur):
        clock = mmss(cur)
        html('<div class="ph-wrap">'
             + phone("scr_home", 0, phone_home(log, cmds, row, cur, t_calib), clock)
             + phone("scr_alerts", 1, phone_alerts(cmds, cur), clock)
             + phone("scr_report", 2, phone_report(log, cmds, cur, t_calib), clock)
             + "</div>")
        st.caption("ℹ️ " + T("app_concept"))

    replay(sim, body)


# =============================================================================
# Page 3: Alerts & device commands
# =============================================================================
def page_alerts(sim: dict):
    cmds = sim["commands"]
    html(f'<div class="nb-section" style="margin-top:.4rem">{T("al_t")}</div>')
    st.markdown(T("al_intro", n=len(cmds)))
    types = list(dict.fromkeys(c["cmd"] for c in cmds))
    sel = st.multiselect(T("al_filter"), options=types, default=types, format_func=lambda c: f'{CMD_STYLE[c][0]} {T("cmd_" + c)}')
    shown = [c for c in cmds if c["cmd"] in sel]
    st.caption(T("al_count", k=len(shown), n=len(cmds)))
    other = "en" if lang() == "ar" else "ar"
    if not shown:
        st.info(T("al_none"))
    items = []
    for c in shown:
        icon, col, sev = CMD_STYLE.get(c["cmd"], ("ℹ️", "#777", "info"))
        alt = cmd_message(c, other)
        raw = json.dumps(c, ensure_ascii=False, default=str)
        items.append(
            f'<div class="nb-feed-item" style="border-inline-start-color:{col}"><div class="ic">{icon}</div>'
            f'<div class="tm nb-ltr">{mmss(c["t"])}</div><div style="flex:1">'
            f'<div><span class="nb-chip" style="background:{SEV_COLORS[sev]}">{T("sev_" + sev)}</span> '
            f'<span class="nb-chip" style="background:{col}">{T("cmd_" + c["cmd"])}</span></div>'
            f'<div class="main" style="margin-top:6px">{cmd_message(c)}</div>'
            f'<div class="alt" dir="{"rtl" if other == "ar" else "ltr"}">{alt}</div>'
            f'<div class="raw">{raw}</div></div></div>')
    c1, c2 = st.columns([2.2, 1])
    with c1:
        html("".join(items))
    with c2:
        html(f'<div class="nb-panel"><div class="nb-section" style="margin-top:0;font-size:1.2rem">🔔 {T("al_toast_t")}</div>'
             f'<p>{T("al_toast_body")}</p></div>')
        st.write("")
        if st.button(T("al_toast_btn"), width="stretch"):
            for c in shown[:4]:
                st.toast(f"**{mmss(c['t'])}** · {cmd_message(c)}", icon=CMD_STYLE.get(c["cmd"], ("ℹ️",))[0])


# =============================================================================
# Page 4: Signal quality
# =============================================================================
def page_sqi(sim: dict, sim_off: dict, summary: dict):
    a_min, b_min = slip_window_min()
    html(f'<div class="nb-section" style="margin-top:.4rem">{T("sq_t")}</div>')
    c1, c2 = st.columns([1.3, 1])
    with c1:
        html(f'<div class="nb-panel"><div class="nb-section" style="margin-top:0;font-size:1.2rem">{T("sq_what_t")}</div>'
             f'<p>{T("sq_what", step=nb.STEP_S)}</p></div>')
        st.markdown("- " + T("sq_eeg", mains=nb.MAINS_HZ) + "\n- " + T("sq_ppg", corr=nb.BEAT_CORR_MIN))
    with c2:
        rules = [T("sq_rule1", sqi_min=nb.SQI_MIN), T("sq_rule2"), T("sq_rule3", calib=nb.SQI_CALIB_MIN),
                 T("sq_rule4"), T("sq_rule5", sec=nb.CHECK_FIT_AFTER_S)]
        html(f'<div class="nb-panel"><div class="nb-section" style="margin-top:0;font-size:1.2rem">{T("sq_rules_t")}</div>'
             '<ol class="nb-steps">' + "".join(f"<li>{r}</li>" for r in rules) + "</ol></div>")

    html(f'<div class="nb-section">{T("sq_cmp_t", a=a_min, b=b_min)}</div>')
    st.markdown(T("sq_cmp_intro"))
    slip = summary["_slip"]
    wo, wi = slip["without_sqi"], slip["with_sqi"]
    red, green = STATE_COLORS["STRESS"], STATE_COLORS["CALM"]
    for title, d, col in ((T("without_sqi"), wo, red), (T("with_sqi"), wi, green)):
        html(f'<div style="font-weight:800;font-size:1.15rem;color:{col};margin-top:.3rem">'
             f'{"❌" if col == red else "✅"} {title}</div>')
        cards_row([
            card(T("sq_false_stress"), ltr(d["windows_labelled_stress"]), T("sq_of_windows", n=d["windows_total"]), col),
            card(T("sq_max_hr"), ltr(f'{d["max_heart_rate_bpm"]:.0f}') + f' <small>{T("unit_bpm")}</small>', "", col),
            card(T("sq_false_calm"), ltr(d["false_calm_sessions"]), "", col),
            card(T("sq_fit_alerts"), ltr(d["check_fit_alerts"]), "", col),
        ])

    html(f'<div class="nb-section">{T("sq_learner_t")}</div>')
    st.caption(T("sq_learner_body"))
    lv_on, lv_off = summary["learned_intervention_values"], summary["learned_intervention_values_without_sqi"]
    arms = list(lv_on)
    fig = go.Figure()
    fig.add_bar(x=[variant_name(a) for a in arms], y=[lv_off[a] for a in arms], name=T("without_sqi"),
                marker_color="#E57373", text=[f"{lv_off[a]:+.2f}" for a in arms], textposition="outside")
    fig.add_bar(x=[variant_name(a) for a in arms], y=[lv_on[a] for a in arms], name=T("with_sqi"),
                marker_color="#66BB6A", text=[f"{lv_on[a]:+.2f}" for a in arms], textposition="outside")
    base_layout(fig, 320)
    fig.update_yaxes(title_text=T("pe_reward_axis"))
    show(fig, "sq_learner")

    html(f'<div class="nb-section">{T("sq_chart_t")}</div>')
    show(slip_figure(sim, sim_off, a_min, b_min), "sq_slip")

    c1, c2 = st.columns(2)
    with c1:
        fig_image(FIG_DIR / "6_sqi_real_ppg.png", "sq_fig6_t")
    with c2:
        fig_image(FIG_DIR / "7_sqi_with_vs_without.png", "sq_fig7_t")


def slip_figure(sim, sim_off, a_min, b_min) -> go.Figure:
    lo, hi = a_min - 1.5, b_min + 1.5
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, row_heights=[0.12, 0.12, 0.46, 0.3], vertical_spacing=0.05)
    order = STATES + ["CALIB"]
    cols = [STATE_COLORS[s] for s in STATES] + [CALIB_COLOR]
    n = len(order)
    scale = []
    for i, c in enumerate(cols):
        scale += [[i / n, c], [(i + 1) / n, c]]
    for r, (res, key) in enumerate(((sim_off, "sq_state_without"), (sim, "sq_state_with")), start=1):
        L = res["log"][(res["log"].t >= lo * 60) & (res["log"].t <= hi * 60)]
        fig.add_trace(go.Heatmap(x=L.t / 60, y=[T(key)], z=[[order.index(s) if s in order else n - 1 for s in L.state]],
                                 zmin=-0.5, zmax=n - 0.5, colorscale=scale, showscale=False,
                                 customdata=[[state_name(s) for s in L.state]],
                                 hovertemplate="%{x:.2f} min · %{customdata}<extra></extra>"), row=r, col=1)
    for res, key, col in ((sim_off, "sq_hr_without", "#E53935"), (sim, "sq_hr_with", "#2E7D32")):
        L = res["log"][(res["log"].t >= lo * 60) & (res["log"].t <= hi * 60)]
        fig.add_scatter(x=L.t / 60, y=L.hr, name=T(key), line=dict(color=col, width=3), row=3, col=1)
    L = sim["log"][(sim["log"].t >= lo * 60) & (sim["log"].t <= hi * 60)]
    for k, col, name in (("sqi_af7", "#90A4AE", "AF7"), ("sqi_af8", "#FF7043", "AF8"),
                         ("sqi_ppg", "#7E57C2", "PPG"), ("sqi", "#1A2733", T("sqi_overall"))):
        fig.add_scatter(x=L.t / 60, y=L[k], name=f"SQI {name}", line=dict(color=col, width=2), row=4, col=1)
    fig.add_hline(y=nb.SQI_MIN, line=dict(color="#E53935", dash="dash", width=1.5), row=4, col=1)
    for res, row_i in ((sim_off, 1), (sim, 2)):
        for c in res["commands"]:
            if lo * 60 <= c["t"] <= hi * 60 and c["cmd"] in ("calm_start", "check_fit", "fit_ok"):
                fig.add_vline(x=c["t"] / 60, line=dict(color=CMD_STYLE[c["cmd"]][1], width=2.5), row=row_i, col=1)
                fig.add_annotation(x=c["t"] / 60, y=0, yref=f"y{row_i}" if row_i > 1 else "y", text=cmd_short(c),
                                   showarrow=False, xanchor="left", font=dict(color="#fff", size=12),
                                   bgcolor=CMD_STYLE[c["cmd"]][1], row=row_i, col=1)
    fig.add_vrect(x0=a_min, x1=b_min, fillcolor="#78909C", opacity=0.13, line_width=0)
    fig.add_annotation(x=(a_min + b_min) / 2, y=1.0, xref="x", yref="paper", yanchor="bottom", showarrow=False,
                       text=f"<b>{T('sq_slip_label')}</b>", font=dict(size=plot_font()["size"]),
                       bgcolor="rgba(255,255,255,.9)")
    base_layout(fig, 620)
    fig.update_yaxes(title_text="bpm", row=3, col=1)
    fig.update_yaxes(title_text="SQI", range=[-0.05, 1.08], row=4, col=1)
    fig.update_xaxes(title_text=T("minutes_axis"), row=4, col=1)
    fig.update_layout(legend=dict(orientation="h", y=-0.12, yanchor="top"))
    return fig


# =============================================================================
# Page 5: Personalisation & recovery
# =============================================================================
def page_personal(sim: dict):
    eps, rc, cmds = sim["episodes"], sim["recovery_checks"], sim["commands"]
    after_key = next((k for k in (eps[0] if eps else {}) if k.startswith("score_after_")), "score_after_90s")
    horizon = float(re.sub(r"\D", "", after_key) or 0)
    html(f'<div class="nb-section" style="margin-top:.4rem">{T("pe_t")}</div>')
    st.markdown(T("pe_intro", h=horizon))

    html(f'<div class="nb-section">{T("pe_episodes_t")}</div>')
    items = []
    for i, e in enumerate(eps, start=1):
        audio = "audio" in e["arm"]
        col = "#1565C0" if audio else "#64B5F6"
        dur = (e.get("end", e["start"]) - e["start"]) / 60
        learned = T("pe_learned_yes") if e["learned"] else T("pe_learned_no")
        items.append(
            card(f'{T("pe_episode", i=i)} · {ltr(mmss(e["start"]))}',
                 num(e["reward_per_min"], "+.2f") + f' <small style="font-size:1rem">z/{T("unit_min")}</small>',
                 f'<b>{variant_name(e["arm"])}</b><br>'
                 f'{T("pe_before")} {num(e["score_before"], ".2f")} → {T("pe_after", h=horizon)} {num(e[after_key], ".2f")}<br>'
                 f'{T("pe_duration")} {num(dur, ".1f")} {T("unit_min")} · {T("pe_lowsqi")} {num(e["low_sqi_fraction"], ".0%")}<br>'
                 f'{"✅" if e["learned"] else "⛔"} {learned}', col))
    if items:
        cards_row(items)

    c1, c2 = st.columns([1.4, 1])
    with c1:
        fig = go.Figure(go.Bar(
            x=[f'{T("pe_episode", i=i + 1)}<br>{variant_name(e["arm"])}' for i, e in enumerate(eps)],
            y=[e["reward_per_min"] for e in eps], text=[f'{e["reward_per_min"]:+.2f}' for e in eps],
            textposition="outside", marker_color=["#1565C0" if "audio" in e["arm"] else "#64B5F6" for e in eps]))
        base_layout(fig, 340, legend=False)
        fig.update_yaxes(title_text=T("pe_reward_axis"))
        show(fig, "pe_bar")
    with c2:
        lv, ln = sim["learner_value"], sim["learner_n"]
        best = max(lv, key=lv.get)
        rows = "".join(
            f'<div style="display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid #ECEFF1">'
            f'<span>{"🏆 " if a == best else ""}{variant_name(a)} <small style="color:#78909C">({T("pe_tries", n=ln[a])})</small></span>'
            f'<b class="nb-ltr">{lv[a]:+.2f}</b></div>' for a in lv)
        html(f'<div class="nb-panel"><div class="nb-section" style="margin-top:0;font-size:1.2rem">{T("pe_best_t")}</div>'
             f'<div style="font-size:1.8rem;font-weight:800;color:#1565C0;margin:.3rem 0">🏆 {variant_name(best)}</div>'
             f'{rows}</div>')

    html(f'<div class="nb-section">{T("pe_rec_t")}</div>')
    rs = next((c for c in cmds if c["cmd"] == "recovery_start"), None)
    re_ = next((c for c in cmds if c["cmd"] == "recovery_end"), None)
    if rs and rc:
        st.markdown(T("pe_rec_intro", base=(rc[0]["t"] - rs["t"]) / 60))
    ext = {c["t"]: c for c in cmds if c["cmd"] == "recovery_extend"}
    items = []
    for c in rc:
        ok = c["recovered"]
        e = ext.get(c["t"])
        status = T("pe_recovered") if ok else T("pe_extended", m=e["extra_min"] if e else "")
        col = STATE_COLORS["CALM"] if ok else "#8E24AA"
        items.append(card(T("pe_check", t=ltr(mmss(c["t"]))), status,
                          f'{T("pe_z_rmssd")}: {num(c["z_rmssd"], "+.2f")}<br>{T("pe_z_alpha")}: {num(c["z_alpha"], "+.2f")}'
                          f'<br>{T("pe_score")}: {num(c["stress_score"], ".2f")}', col))
    if items:
        cards_row(items)
    if re_:
        st.markdown(f"**{T('pe_total', m=re_['minutes'])}**")
    if rc:
        x = [mmss(c["t"]) for c in rc]
        fig = go.Figure()
        fig.add_scatter(x=x, y=[c["z_rmssd"] for c in rc], name=T("pe_z_rmssd"), mode="lines+markers",
                        line=dict(color="#6A1B9A", width=3), marker=dict(size=12))
        fig.add_scatter(x=x, y=[c["z_alpha"] for c in rc], name=T("pe_z_alpha"), mode="lines+markers",
                        line=dict(color="#43A047", width=3), marker=dict(size=12, symbol="square"))
        fig.add_scatter(x=x, y=[c["stress_score"] for c in rc], name=T("pe_score"), mode="lines+markers",
                        line=dict(color="#1A2733", width=2, dash="dot"), marker=dict(size=10))
        for xi, c in zip(x, rc):
            fig.add_annotation(x=xi, y=max(c["z_rmssd"], c["z_alpha"], c["stress_score"]) + 0.25,
                               text="✓" if c["recovered"] else "+", showarrow=False,
                               font=dict(size=22, color=STATE_COLORS["CALM"] if c["recovered"] else "#8E24AA"))
        base_layout(fig, 340)
        fig.update_yaxes(title_text="z")
        show(fig, "pe_rec")


# =============================================================================
# Page 6: Validation
# =============================================================================
def page_valid(real: dict, real_live: bool, summary: dict):
    html(f'<div class="nb-section" style="margin-top:.4rem">{T("va_t")}</div>')
    st.markdown(T("va_intro"))
    st.caption(("🟢 " + T("va_src_live")) if real_live else ("🟠 " + T("va_src_file")))
    html(f'<div class="nb-section">{T("va_ppg_t")}</div>')
    cards_row([
        card(T("va_hr"), ltr(f'{real["hr_mae_bpm"]}') + f' <small>{T("unit_bpm")}</small>', T("va_hr_sub"), "#7E57C2"),
        card(T("va_rmssd"), ltr(f'{real["rmssd_mae_ms"]}') + f' <small>{T("unit_ms")}</small>', T("va_rmssd_sub"), "#6A1B9A"),
        card(T("va_rmssd5"), ltr(f'{real["rmssd_5min_ppg_ms"]} / {real["rmssd_5min_ecg_ms"]}') + f' <small>{T("unit_ms")}</small>',
             T("va_rmssd5_sub"), "#455A64"),
    ])
    fig_image(FIG_DIR / "1_real_ppg_vs_ecg.png", "va_fig1_t")

    s = real.get("sqi_test", {})
    if s:
        html(f'<div class="nb-section">{T("va_sqi_t")}</div>')
        st.caption(T("va_sqi_note"))
        cards_row([
            card(T("va_flagged"), ltr(f'{s["beats_in_artifacts_flagged_bad"]:.0%}'), "", STATE_COLORS["CALM"]),
            card(T("va_wrong"), ltr(f'{s["clean_beats_wrongly_flagged_bad"]:.0%}'), "", STATE_COLORS["CALM"]),
            card(T("va_err_hr"), ltr(f'{s["hr_mae_without_sqi_bpm"]} → {s["hr_mae_with_sqi_bpm"]}'), T("m_slip_sub"), "#00838F"),
            card(T("va_err_rmssd"), ltr(f'{s["rmssd_mae_without_sqi_ms"]} → {s["rmssd_mae_with_sqi_ms"]}'), T("m_slip_sub"), "#00838F"),
            card(T("va_kept"), ltr(s["windows_kept_with_sqi"]), "", "#455A64"),
        ])
        c1, c2 = st.columns([1, 1.6])
        with c1:
            labels = [T("va_err_hr"), T("va_err_rmssd")]
            fig = go.Figure()
            fig.add_bar(x=labels, y=[s["hr_mae_without_sqi_bpm"], s["rmssd_mae_without_sqi_ms"]], name=T("without_sqi"),
                        marker_color="#E57373", text=[s["hr_mae_without_sqi_bpm"], s["rmssd_mae_without_sqi_ms"]],
                        textposition="outside")
            fig.add_bar(x=labels, y=[s["hr_mae_with_sqi_bpm"], s["rmssd_mae_with_sqi_ms"]], name=T("with_sqi"),
                        marker_color="#66BB6A", text=[s["hr_mae_with_sqi_bpm"], s["rmssd_mae_with_sqi_ms"]],
                        textposition="outside")
            base_layout(fig, 360, T("va_bar_t"))
            show(fig, "va_bar")
        with c2:
            fig_image(FIG_DIR / "6_sqi_real_ppg.png", "va_fig6_t")

    wl = summary.get("window_level")
    if wl:
        html(f'<div class="nb-section">{T("va_window_t")}</div>')
        st.markdown(T("va_window_note", step=nb.STEP_S, acc=wl["agreement_with_virtual_truth"]))
        cards_row([card(f'{STATE_ICONS[k]} {state_name(k)}', ltr(f"{v:.0%}"), k, STATE_COLORS[k])
                   for k, v in wl["per_state_recall"].items()])


# =============================================================================
# Page 7: Honesty note
# =============================================================================
def page_honesty():
    html(f'<div class="nb-section" style="margin-top:.4rem">{T("ho_t")}</div>')
    html(f'<div class="nb-honest" style="border-inline-start-color:{STATE_COLORS["DISTRACTED"]}">'
         f'<h3>🧪 {T("ho_sim_t")}</h3><p>{md_bold(T("ho_sim"))}</p></div>')
    html(f'<div class="nb-honest" style="border-inline-start-color:{STATE_COLORS["CALM"]}">'
         f'<h3>📈 {T("ho_real_t")}</h3><p>{md_bold(T("ho_real"))}</p></div>')
    html(f'<div class="nb-honest" style="border-inline-start-color:{STATE_COLORS["FOCUSED"]}">'
         f'<h3>🎧 {T("ho_muse_t")}</h3><p>{T("ho_muse")}</p></div>')
    st.code("python neuroband_analysis.py --muse rec.csv", language="bash")
    st.caption(T("ho_numbers"))


def md_bold(s: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)


# =============================================================================
# Main
# =============================================================================
def main():
    init_state()
    inject_css()
    header()
    with st.spinner(T("loading")):
        sim = load_sim(True)
        sim_off = load_sim(False)
    summary = build_summary(sim, sim_off)
    real, real_live = get_real(summary)
    ensure_fig7(sim, sim_off)
    if not st.session_state.get("present"):
        sidebar(sim, real_live)

    page = st.session_state.get("page", "overview")
    if page == "overview":
        page_overview(sim, summary, real)
    elif page == "live":
        page_live(sim)
    elif page == "app":
        page_app(sim)
    elif page == "alerts":
        page_alerts(sim)
    elif page == "sqi":
        page_sqi(sim, sim_off, summary)
    elif page == "personal":
        page_personal(sim)
    elif page == "valid":
        page_valid(real, real_live, summary)
    else:
        page_honesty()


main()
