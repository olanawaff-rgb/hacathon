"""
BASIRA (بصيرة): bilingual (Arabic / English) presentation dashboard.

Run:  streamlit run app.py

The dashboard imports `neuroband_analysis.py` unchanged and only *displays*
what it computes. All visible text lives in `i18n.py`.
"""

from __future__ import annotations

import contextlib
import io
import gzip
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
# Display palette from the BASIRA app design (Figma "Foundations"); the algorithm's own colours are untouched.
STATE_COLORS = {"CALM": "#3DDC97", "FOCUSED": "#4C8DFF", "DISTRACTED": "#9B6BFF", "STRESS": "#FF8A65"}
STATE_COLORS.update({k: v for k, v in nb.STATE_COLORS.items() if k not in STATE_COLORS})
CALIB_COLOR = "#B8BCC6"
RECOVERY_COLOR = "#7C83FF"
ALERT_COLOR = "#FFB547"
INK = "#14161C"
STATE_ICONS = {"CALM": "🌿", "FOCUSED": "🎯", "DISTRACTED": "💭", "STRESS": "⚡", "CALIB": "🧭"}
MODE_ICONS = {"MONITOR": "👁️", "CALM_SESSION": "🌬️", "RECOVERY": "🌙", "CALIBRATION": "🧭"}
ASSETS = HERE / "assets"
ORB_FILES = {"CALM": "orb_calm.png", "FOCUSED": "orb_focused.png", "DISTRACTED": "orb_distracted.png",
             "STRESS": "orb_stress.png", "CALIB": "orb_calib.png", "WEAK": "orb_calib.png",
             "BREATHE": "orb_breathing.png", "RECOVERY": "orb_recovery.png"}
ORB_COLORS = {**STATE_COLORS, "CALIB": CALIB_COLOR, "WEAK": CALIB_COLOR, "BREATHE": STATE_COLORS["STRESS"],
              "RECOVERY": RECOVERY_COLOR}

CMD_STYLE = {  # icon, colour
    "calibration_done": ("🧭", "#8A8F9C"),
    "focus_nudge": ("📳", STATE_COLORS["DISTRACTED"]),
    "calm_start": ("🌬️", STATE_COLORS["STRESS"]),
    "calm_end": ("⏹️", STATE_COLORS["CALM"]),
    "check_fit": ("⚠️", ALERT_COLOR),
    "fit_ok": ("✅", STATE_COLORS["CALM"]),
    "recovery_start": ("🌙", RECOVERY_COLOR),
    "recovery_extend": ("⏳", RECOVERY_COLOR),
    "recovery_end": ("🏁", RECOVERY_COLOR),
}
LED_COLORS = {"soft_white": "#FFF8E1", "amber": ALERT_COLOR, "dim_purple": RECOVERY_COLOR, "off": "#3A3F47"}

PAGES = ["live", "sqi", "personal", "valid", "honesty"]
PAGE_KEYS = {"live": "nav_live", "sqi": "nav_sqi", "personal": "nav_personal", "valid": "nav_valid", "honesty": "nav_honesty"}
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

st.set_page_config(page_title="BASIRA · بصيرة", page_icon="👁️", layout="wide",
                   initial_sidebar_state="expanded")


# =============================================================================
# Data (cached on disk, so the app opens fast and works offline)
# =============================================================================
DATA_DIR = HERE / "data"


@st.cache_data(show_spinner=False)
def load_sim(use_sqi: bool) -> dict:
    """One full closed-loop run of the unchanged algorithm.
    Read from data/ (written by precompute.py) so the app opens in seconds;
    only if that file is missing is the simulation run live."""
    pre = DATA_DIR / ("sim_sqi.json.gz" if use_sqi else "sim_nosqi.json.gz")
    if pre.exists():
        with gzip.open(pre, "rt", encoding="utf-8") as f:
            d = json.load(f)
        d["log"] = pd.DataFrame(d["log"])
        return d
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


@st.cache_data(show_spinner=False)
def load_real() -> dict:
    """PPG-vs-ECG check on the real NeuroKit2 recording (needs the download once).
    Read from data/real.json when present. Raises on failure, so a failure is never cached."""
    pre = DATA_DIR / "real.json"
    if pre.exists():
        return json.loads(pre.read_text(encoding="utf-8"))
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


def dur_text(m: float, lg: str | None = None) -> str:
    """A number of minutes in natural wording (Arabic dual and plural: دقيقة / دقيقتين / 3 دقائق / 11 دقيقة)."""
    lg = lg or lang()
    m = float(m)
    if lg == "en":
        return f"{m:g} min"
    if m == 1:
        return "دقيقة واحدة"
    if m == 2:
        return "دقيقتين"
    if m.is_integer() and 3 <= m <= 10:
        return f"{iso(int(m))} دقائق"
    return f"{iso(format(m, 'g'))} دقيقة"


def dur_kw(m: float, lg: str | None = None) -> dict:
    """{dur} and {dur_l} ("for N minutes": لدقيقتين / لـ3 دقائق) placeholders."""
    d = dur_text(m, lg)
    if (lg or lang()) == "en":
        return {"dur": d, "dur_l": d}
    return {"dur": d, "dur_l": ("ل" if float(m) in (1, 2) else "لـ") + d}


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
        return T("msg_recovery_extend", lg, reason=reason, **dur_kw(c["extra_min"], lg))
    if cmd == "recovery_end":
        return T("msg_recovery_end_ok" if c.get("recovered") else "msg_recovery_end_no", lg, **dur_kw(c["minutes"], lg))
    return T(f"msg_{cmd}", lg)


def cmd_short(c: dict) -> str:
    return T(f"short_{c['cmd']}", **({"extra_min": c["extra_min"]} if "extra_min" in c else {}))


def card(label: str, value: str, sub: str = "", color: str = "#4C8DFF") -> str:
    plain = re.sub(r"<[^>]+>", "", re.sub(r"<small.*?</small>", "", value))
    is_num = not re.search(r"[A-Za-z\u0600-\u06FF]", plain)
    return (f'<div class="nb-card" style="--c:{color}">'
            f'<div class="nb-card-label"><i></i><span>{label}</span></div>'
            f'<div class="nb-card-value{" num" if is_num else ""}">{value}</div>'
            f'<div class="nb-card-sub">{sub}</div></div>')


def cards_row(items: list[str], cols: int | None = None):
    n = cols or len(items)
    st.markdown(f'<div class="nb-grid" style="grid-template-columns:repeat({n},minmax(0,1fr))">'
                + "".join(items) + "</div>", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def asset_uri(name: str) -> str:
    import base64
    path = ASSETS / name
    if not path.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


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
    fam = "Alexandria, Poppins, 'Segoe UI', sans-serif" if lang() == "ar" else "Poppins, Alexandria, 'Segoe UI', sans-serif"
    return dict(family=fam, size=17 if big else 13.5, color=INK)


def base_layout(fig: go.Figure, height: int, title: str | None = None, legend=True):
    big = st.session_state.get("present", False)
    fig.update_layout(
        height=int(height * (1.25 if big else 1.0)), font=plot_font(),
        margin=dict(l=60, r=60, t=85 if title else 30, b=45),
        title=dict(text=title, x=0.5 if lang() == "ar" else 0.0, xanchor="center" if lang() == "ar" else "left",
                   y=0.985, yref="container", yanchor="top") if title else None,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        showlegend=legend, legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hoverlabel=dict(font=plot_font()),
    )
    fig.update_xaxes(gridcolor="rgba(20,22,28,.07)", zeroline=False, linecolor="rgba(20,22,28,.12)")
    fig.update_yaxes(gridcolor="rgba(20,22,28,.07)", zeroline=False)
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
@import url('https://fonts.googleapis.com/css2?family=Alexandria:wght@400;500;600;700;800&family=Poppins:wght@400;500;600;700&family=Doto:wght@700;900&display=swap');
:root { --nb-font: 'Poppins','Alexandria','Segoe UI',Tahoma,sans-serif; --nb-num: 'Doto','Poppins',monospace;
  --ink: #14161C; --muted: #8A8F9C; --glass: rgba(255,255,255,.62); --glass-b: rgba(255,255,255,.85);
  --tint: #4C8DFF; --r: 28px; }
html, body, .stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp button, .stApp input, .stApp textarea, .stApp [data-testid="stMarkdownContainer"],
.stApp [data-baseweb="select"] *, .stApp [data-testid="stToast"], .stApp [data-testid="stWidgetLabel"] * {
  font-family: var(--nb-font) !important; letter-spacing: 0;
}
.stApp code, .stApp pre, .stApp pre * { font-family: 'JetBrains Mono', ui-monospace, monospace !important; }
.stApp { background: #F2F2F2; color: var(--ink); }
[data-testid="stMain"] { background:
  radial-gradient(900px 520px at 85% -8%, color-mix(in srgb, var(--tint) 30%, transparent), transparent 70%),
  radial-gradient(700px 480px at 0% 30%, color-mix(in srgb, var(--tint) 14%, transparent), transparent 70%);
  transition: background .8s; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: rgba(255,255,255,.55); backdrop-filter: blur(18px); border: 0; }
.block-container { padding-top: 2rem; max-width: 1440px; }
h1, h2, h3 { letter-spacing: 0 !important; color: var(--ink); }
.nb-hero { display: flex; align-items: center; gap: 14px; }
.nb-hero img { width: 54px; height: 54px; }
.nb-hero h1 { font-size: 2.1rem; font-weight: 700; margin: 0; line-height: 1.2; padding: 0; }
.nb-hero p { font-size: 1rem; color: var(--muted); margin: 0; }
.nb-section { font-size: 1.35rem; font-weight: 700; margin: 1.5rem 0 .6rem 0; color: var(--ink); }
.nb-lead { color: var(--muted); font-size: 1rem; margin: -.3rem 0 .8rem 0; }
.nb-glass, .nb-panel, .nb-card, .nb-honest, .nb-hb-wrap, .orb-card, .st-card {
  background: var(--glass); backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px);
  border: 1px solid var(--glass-b); border-radius: var(--r); box-shadow: 0 10px 30px rgba(20,22,28,.06); }
.nb-panel { padding: 1.2rem 1.4rem; height: 100%; }
.nb-panel p { font-size: 1.02rem; line-height: 1.75; margin: 0; }
.nb-grid { display: grid; gap: 14px; margin: .4rem 0 1rem 0; }
.nb-card { padding: 16px 18px; position: relative; overflow: hidden; }
.nb-card::after { content: ""; position: absolute; width: 140px; height: 140px; border-radius: 50%; inset-inline-end: -50px; bottom: -60px;
  background: var(--c, #4C8DFF); opacity: .22; filter: blur(28px); }
.nb-card-label { font-size: .92rem; color: var(--muted); font-weight: 500; min-height: 2.4em; line-height: 1.3; display: flex; gap: 8px; align-items: flex-start; }
.nb-card-label i { width: 9px; height: 9px; border-radius: 50%; background: var(--c); flex: none; margin-top: .4em; }
.nb-card-value { font-size: 1.45rem; font-weight: 700; line-height: 1.2; margin-top: .25rem; color: var(--ink); }
.nb-card-value.num { font-family: var(--nb-num) !important; font-weight: 900; font-size: 2.4rem; }
.nb-card-value small { font-family: var(--nb-font) !important; font-size: .9rem; font-weight: 500; color: var(--muted); }
.nb-card-sub { font-size: .85rem; color: var(--muted); margin-top: .3rem; line-height: 1.5; position: relative; z-index: 1; }
/* live: orb card */
.orb-card { padding: 18px 18px 20px 18px; text-align: center; }
.orb-top { display: flex; justify-content: space-between; align-items: flex-start; }
.orb-top .lbl { color: var(--muted); font-size: .9rem; }
.nb-clock { font-family: var(--nb-num) !important; font-size: 2.1rem; font-weight: 900; color: var(--ink); line-height: 1.05; direction: ltr; }
.nb-clock small { font-family: var(--nb-font) !important; font-size: .85rem; color: var(--muted); font-weight: 500; display: block; }
@keyframes orb-float { 0%,100% { transform: translateY(0) scale(1); } 50% { transform: translateY(-6px) scale(1.025); } }
.orb-img { width: 230px; max-width: 80%; margin: -6px auto 0 auto; display: block; animation: orb-float 5s ease-in-out infinite; }
.orb-chip { display: inline-flex; align-items: center; gap: 7px; border-radius: 999px; padding: 4px 14px; font-size: .9rem; font-weight: 600;
  background: color-mix(in srgb, var(--c) 22%, white); color: var(--ink); }
.orb-chip i { width: 8px; height: 8px; border-radius: 50%; background: var(--c); }
.orb-h { font-size: 1.75rem; font-weight: 700; margin: .45rem 0 .1rem 0; line-height: 1.35; color: var(--ink); }
.orb-s { color: var(--muted); font-size: 1rem; min-height: 1.6em; }
.pill-row { display: flex; gap: 8px; justify-content: center; flex-wrap: wrap; margin-top: 12px; }
.pill { display: inline-flex; align-items: center; gap: 6px; border-radius: 999px; padding: 5px 13px; font-size: .86rem; font-weight: 500;
  background: rgba(255,255,255,.75); border: 1px solid var(--glass-b); color: var(--ink); }
.pill i { width: 8px; height: 8px; border-radius: 50%; background: var(--c, #3DDC97); }
.pill.dark { background: var(--ink); color: #fff; border-color: var(--ink); }
.nb-warn { margin-top: 10px; border-radius: 18px; padding: 8px 14px; background: color-mix(in srgb, #FFB547 22%, white); color: #7A4B00;
  font-weight: 600; font-size: .92rem; }
/* live: stat cards */
.st-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.st-card { padding: 14px 16px; position: relative; overflow: hidden; min-height: 132px; }
.st-card::after { content: ""; position: absolute; width: 170px; height: 170px; border-radius: 50%; inset-inline-start: -40px; bottom: -80px;
  background: var(--c); opacity: .35; filter: blur(30px); }
.st-card .lb { color: var(--muted); font-size: .9rem; position: relative; z-index: 1; }
.st-card .v { font-family: var(--nb-num) !important; font-weight: 900; font-size: 2.9rem; line-height: 1.1; color: var(--ink); direction: ltr;
  position: relative; z-index: 1; margin-top: 6px; }
.st-card .u { font-size: .85rem; color: var(--muted); position: relative; z-index: 1; }
.st-card.wide { grid-column: 1 / -1; min-height: 0; }
.nb-hb-wrap { padding: 8px 12px 12px 12px; text-align: center; margin-top: 12px; }
.nb-hb-legend { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; font-size: .8rem; color: var(--muted); }
.nb-hb-legend b { display: block; font-size: .88rem; color: var(--ink); font-weight: 600; }
.nb-sub-t { font-weight: 600; font-size: 1rem; color: var(--ink); text-align: center; margin-bottom: 2px; }
/* other pages */
.nb-steps { counter-reset: s; list-style: none; padding: 0; margin: 0; }
.nb-steps li { counter-increment: s; position: relative; padding-inline-start: 2.6em; margin: .55em 0; font-size: 1rem; line-height: 1.5; }
.nb-steps li::before { content: counter(s); position: absolute; inset-inline-start: 0; top: 0; width: 1.9em; height: 1.9em;
  border-radius: 50%; background: var(--ink); color: #fff; display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: .9em; }
.nb-honest { padding: 1.2rem 1.4rem; margin-bottom: 14px; position: relative; overflow: hidden; }
.nb-honest::after { content: ""; position: absolute; width: 220px; height: 220px; border-radius: 50%; inset-inline-end: -80px; top: -90px;
  background: var(--c); opacity: .28; filter: blur(36px); }
.nb-honest h3 { margin: 0 0 .4rem 0; font-size: 1.2rem; font-weight: 700; }
.nb-honest p { font-size: 1.03rem; line-height: 1.8; margin: 0; }
.nb-tag { font-weight: 700; font-size: 1.05rem; margin-top: .3rem; display: flex; align-items: center; gap: 8px; }
.nb-tag i { width: 10px; height: 10px; border-radius: 50%; background: var(--c); }
/* widgets: black pills like the app */
[data-testid="stBaseButton-primary"] { background: var(--ink) !important; border-color: var(--ink) !important; color: #fff !important; border-radius: 999px !important; }
[data-testid="stBaseButton-secondary"] { background: rgba(255,255,255,.7) !important; border: 1px solid var(--glass-b) !important; border-radius: 999px !important; color: var(--ink) !important; }
[data-testid="stButtonGroup"] { background: rgba(255,255,255,.55); border-radius: 999px; padding: 4px; border: 1px solid var(--glass-b); width: fit-content; }
[data-testid="stButtonGroup"] button { border: 0 !important; border-radius: 999px !important; background: transparent !important; color: var(--ink) !important; }
[data-testid="stButtonGroup"] button[aria-checked="true"] { background: var(--ink) !important; color: #fff !important; }
[data-testid="stButtonGroup"] button[aria-checked="true"] p { color: #fff !important; }
[data-testid="stButtonGroup"] button { padding: 6px 16px !important; }
div[data-testid="stSegmentedControl"] button p, [data-testid="stButtonGroup"] button p { font-size: .98rem; font-weight: 500; }
/* charts, images, sliders and code stay left-to-right in both languages */
[data-testid="stPlotlyChart"], .stPlotlyChart, [data-testid="stImage"], [data-testid="stSlider"],
.stCode, [data-testid="stCode"], .nb-ltr { direction: ltr !important; }
[data-testid="stPlotlyChart"] { background: var(--glass); border: 1px solid var(--glass-b); border-radius: var(--r); padding: 6px 4px; }
[data-testid="stImage"] img { border-radius: 20px; }
[data-testid="stToast"] { font-size: 1.02rem; border-radius: 22px; }
"""
    if rtl:
        css += """
:root { --nb-font: 'Alexandria','Poppins','Segoe UI',Tahoma,sans-serif; }
/* RTL only for the content. The outer frame / sidebar section stay LTR, otherwise the
   collapsed sidebar slides the wrong way and leaves a strip of letters on the page. */
[data-testid="stMain"], [data-testid="stSidebarUserContent"] { direction: rtl; }
.stApp [data-testid="stMarkdownContainer"], .stApp h1, .stApp h2, .stApp h3, .stApp label, .stApp p, .stApp li { text-align: right; line-height: 1.6; }
.stApp [data-testid="stMarkdownContainer"] ul, .stApp [data-testid="stMarkdownContainer"] ol { padding-right: 1.4em; padding-left: 0; }
.orb-card p, .orb-card div { text-align: center; }
.nb-hero h1, .nb-section { line-height: 1.45; }
[data-testid="stToast"] { direction: rtl; text-align: right; }
"""
    if big:
        css += """
html { font-size: 19px; }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"],
[data-testid="stSidebarCollapseButton"] { display: none !important; }
header[data-testid="stHeader"] { display: none !important; }
.block-container { padding-top: 1rem; max-width: 100% !important; padding-left: 2.2rem; padding-right: 2.2rem; }
.orb-img { width: 290px; }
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
    page = q.get("page", "live")
    ss["page"] = page if page in PAGES else "live"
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
        logo = asset_uri(ORB_FILES["FOCUSED"])
        img = f'<img src="{logo}" alt=""/>' if logo else ""
        html(f'<div class="nb-hero">{img}<div><h1>{T("app_title")}</h1><p>{T("app_tagline")} · <b style="color:var(--ink);font-weight:600">{T("app_motto")}</b></p></div></div>')
    with c2:
        st.segmented_control(T("lang_label"), options=["ar", "en"], key="lang",
                             format_func=lambda x: {"ar": "عربي", "en": "English"}[x],
                             selection_mode="single", required=True, label_visibility="collapsed")
    with c3:
        st.toggle(T("present_label"), key="present", help=T("present_help"))
    st.segmented_control(T("nav_label"), options=PAGES, key="page", format_func=lambda p: T(PAGE_KEYS[p]),
                         selection_mode="single", required=True, label_visibility="collapsed")


def sidebar(sim: dict, real_live: bool):
    with st.sidebar:
        st.markdown(f"### {T('app_title')}")
        st.markdown(T("sb_about_body"))
        st.caption(T("sb_tip"))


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
        rings = (f'<circle class="nb-ring {ring}" cx="80" cy="118" r="16" fill="none" stroke="#7C83FF" stroke-width="4"/>'
                 f'<circle class="nb-ring {ring}" cx="240" cy="118" r="16" fill="none" stroke="#7C83FF" stroke-width="4"/>')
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
  <linearGradient id="band" x1="0" x2="1"><stop offset="0" stop-color="#14161C"/><stop offset=".5" stop-color="#3A3F47"/><stop offset="1" stop-color="#14161C"/></linearGradient></defs>
 <path d="M30 140 C 40 30, 280 30, 290 140" stroke="url(#band)" stroke-width="30" fill="none" stroke-linecap="round"/>
 {rings}
 <circle cx="80" cy="118" r="9" fill="#7C83FF" opacity=".9"/><circle cx="240" cy="118" r="9" fill="#7C83FF" opacity=".9"/>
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
    fig.add_vline(x=x, line=dict(color=INK, width=2, dash="dot"))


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
    f1.add_scatter(x=x, y=vis.get("alpha"), name=T("alpha"), line=dict(color=STATE_COLORS["CALM"], width=2.4))
    f1.add_scatter(x=x, y=vis.get("beta"), name=T("beta"), line=dict(color=STATE_COLORS["STRESS"], width=2.4))
    f1.add_scatter(x=x, y=vis.get("tbr"), name=T("tbr"), line=dict(color=STATE_COLORS["DISTRACTED"], width=2.4), secondary_y=True)
    base_layout(f1, 300, T("ch_eeg_t"))
    f1.update_xaxes(range=xr, title_text=T("minutes_axis"))
    f1.update_yaxes(title_text=T("rel_power"), secondary_y=False)
    f1.update_yaxes(title_text=T("tbr"), secondary_y=True, showgrid=False)
    add_now(f1, nowx)
    # heart
    f2 = make_subplots(specs=[[{"secondary_y": True}]])
    f2.add_scatter(x=x, y=vis.get("hr"), name=T("hr"), line=dict(color=STATE_COLORS["STRESS"], width=2.4))
    f2.add_scatter(x=x, y=vis.get("rmssd"), name=T("rmssd"), line=dict(color=STATE_COLORS["FOCUSED"], width=2.4), secondary_y=True)
    base_layout(f2, 300, T("ch_heart_t"))
    f2.update_xaxes(range=xr, title_text=T("minutes_axis"))
    f2.update_yaxes(title_text="bpm", secondary_y=False)
    f2.update_yaxes(title_text="ms", secondary_y=True, showgrid=False)
    add_now(f2, nowx)
    # stress + commands
    f3 = go.Figure()
    y = vis.get("stress_score")
    f3.add_scatter(x=x, y=y, name=T("stress_score"), line=dict(color=INK, width=2.4), fill="tozeroy",
                   fillcolor="rgba(255,138,101,.12)")
    ymax = float(np.nanmax(log["stress_score"])) if "stress_score" in log else 1.0
    ymin = float(np.nanmin(log["stress_score"])) if "stress_score" in log else 0.0
    for i, c in enumerate([c for c in cmds if c["t"] <= upto]):
        col = CMD_STYLE.get(c["cmd"], ("", "#777"))[1]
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
            gauge=dict(axis=dict(range=[0, 1], tickvals=[nb.SQI_MIN], tickfont=dict(size=11)),
                       bar=dict(color=col, thickness=0.75), bgcolor="rgba(20,22,28,.07)", borderwidth=0,
                       threshold=dict(line=dict(color=INK, width=3), thickness=0.9, value=nb.SQI_MIN))),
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
            html(f'<div class="nb-clock">{mmss(cur)}<small>/ {mmss(t_end)}</small></div>')
        ss["live_slider"] = cur
        st.select_slider(T("time"), options=list(times), key="live_slider", format_func=mmss,
                         on_change=on_slider, help=T("time_help"), label_visibility="collapsed")
        body(row, cur)

    frag()


def orb_key(det: str, mode: str, row: pd.Series, cur: float, t_calib: float) -> str:
    if cur < t_calib:
        return "CALIB"
    if not bool(row.get("valid", True)):
        return "WEAK"
    if mode == "CALM_SESSION":
        return "BREATHE"
    if mode == "RECOVERY":
        return "RECOVERY"
    return det if det in STATE_COLORS else "CALIB"


def page_live(sim: dict):
    log, cmds = sim["log"], sim["commands"]
    t_end = float(log.t.iloc[-1])
    t_calib = calib_done_t(cmds)
    html(f'<div class="nb-section" style="margin-top:.6rem">{T("live_t")}</div>'
         f'<div class="nb-lead">{T("live_intro", minutes=t_end / 60)}</div>')

    def body(row, cur):
        dev = device_state(cmds, cur)
        mode = "CALIBRATION" if cur < t_calib else dev["mode"]
        det = "CALIB" if (row.state == "CALIB" or cur < t_calib) else row.state
        truth = row.truth
        ok = orb_key(det, mode, row, cur, t_calib)
        colr = ORB_COLORS[ok]
        html(f"<style>:root {{ --tint: {colr}; }}</style>")
        fmt = lambda v, d: "--" if v is None or pd.isna(v) else f"{v:.{d}f}"
        sqi = row.get("sqi")
        sqi_ok = sqi is not None and not pd.isna(sqi) and sqi >= nb.SQI_MIN

        a, b, c = st.columns([1.25, 1.1, 1.0])
        with a:
            chip = T("state_WEAK") if ok == "WEAK" else state_name(det)
            sub_txt = T("orb_s_BREATHE", variant=variant_name(dev["variant"])) if ok == "BREATHE" and dev["variant"] else T(f"orb_s_{ok}")
            same = det == truth
            truth_pill = (f'<span class="pill" title="{T("true_state_help")}"><i style="--c:{STATE_COLORS[truth]}"></i>'
                          f'{T("true_state")}: {state_name(truth)} {"✓" if same else "≠"}</span>') if det != "CALIB" else ""
            warn = ""
            if int(row.get("channels_used", 2)) < 2 and ok != "WEAK":
                ch = "AF8" if row.sqi_af8 < row.sqi_af7 else "AF7"
                warn = f'<div class="nb-warn">🔌 {T("dropped", ch=ch)}</div>'
            html(f'<div class="orb-card" style="--c:{colr}">'
                 f'<div class="orb-top"><span class="lbl">{T("study_session")}</span>'
                 f'<span class="pill dark">{MODE_ICONS[mode]} {T("mode_" + mode)}</span></div>'
                 f'<img class="orb-img" src="{asset_uri(ORB_FILES[ok])}" alt=""/>'
                 f'<span class="orb-chip"><i></i>{chip}</span>'
                 f'<div class="orb-h">{T("orb_h_" + ok)}</div><div class="orb-s">{sub_txt}</div>'
                 f'<div class="pill-row"><span class="pill"><i style="--c:{STATE_COLORS["CALM"] if sqi_ok else STATE_COLORS["STRESS"]}"></i>'
                 f'{T("signal")} {ltr(fmt(sqi, 2))}</span>{truth_pill}</div>{warn}</div>')
        with b:
            score = row.get("stress_score")
            html('<div class="st-grid">'
                 f'<div class="st-card" style="--c:{STATE_COLORS["STRESS"]}"><div class="lb">♡ {T("readout_hr")}</div>'
                 f'<div class="v">{fmt(row.get("hr"), 0)}</div><div class="u">{T("unit_bpm")}</div></div>'
                 f'<div class="st-card" style="--c:{STATE_COLORS["FOCUSED"]}"><div class="lb">∿ {T("readout_rmssd")}</div>'
                 f'<div class="v">{fmt(row.get("rmssd"), 0)}</div><div class="u">{T("unit_ms")}</div></div>'
                 f'<div class="st-card wide" style="--c:{colr}"><div class="lb">{T("readout_score")}</div>'
                 f'<div class="v">{fmt(score, 2)}</div></div></div>')
            aud = {"none": T("aud_none"), "guide": T("aud_guide")}.get(dev["audio"]) or T("aud_" + dev["audio"])
            html(f'<div class="nb-hb-wrap"><div class="nb-sub-t" style="margin-top:6px">{T("headband_t")}</div>'
                 f'{svg_img(headband_svg(dev, row.sqi_af7, row.sqi_af8, row.sqi_ppg), "width:100%;max-height:190px")}'
                 f'<div class="nb-hb-legend">'
                 f'<div>💡 {T("led")}<b>{T("led_" + dev["led"])}</b></div>'
                 f'<div>📳 {T("haptic")}<b>{T("hap_" + dev["haptic"])}</b></div>'
                 f'<div>🔊 {T("audio")}<b>{aud}</b></div></div></div>')
        with c:
            html(f'<div class="nb-sub-t">{T("sqi_gauges_t")}</div>')
            show(gauges_figure(row), "g_sqi")
            st.caption(T("gauge_help", sqi_min=nb.SQI_MIN))

        html(f'<div class="nb-section" style="font-size:1.1rem">{T("strip_t")}</div>')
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
        html(f'<div class="nb-tag" style="--c:{col}"><i></i>{title}</div>')
        cards_row([
            card(T("sq_false_stress"), ltr(d["windows_labelled_stress"]), T("sq_of_windows", n=d["windows_total"]), col),
            card(T("sq_max_hr"), ltr(f'{d["max_heart_rate_bpm"]:.0f}') + f' <small>{T("unit_bpm")}</small>', "", col),
            card(T("sq_false_calm"), ltr(d["false_calm_sessions"]), "", col),
            card(T("sq_fit_alerts"), ltr(d["check_fit_alerts"]), "", col),
        ])

    html(f'<div class="nb-section">{T("sq_chart_t")}</div>')
    show(slip_figure(sim, sim_off, a_min, b_min), "sq_slip")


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
    for res, key, col in ((sim_off, "sq_hr_without", STATE_COLORS["STRESS"]), (sim, "sq_hr_with", STATE_COLORS["CALM"])):
        L = res["log"][(res["log"].t >= lo * 60) & (res["log"].t <= hi * 60)]
        fig.add_scatter(x=L.t / 60, y=L.hr, name=T(key), line=dict(color=col, width=3), row=3, col=1)
    L = sim["log"][(sim["log"].t >= lo * 60) & (sim["log"].t <= hi * 60)]
    for k, col, name in (("sqi_af7", STATE_COLORS["CALM"], "AF7"), ("sqi_af8", STATE_COLORS["STRESS"], "AF8"),
                         ("sqi_ppg", STATE_COLORS["DISTRACTED"], "PPG"), ("sqi", INK, T("sqi_overall"))):
        fig.add_scatter(x=L.t / 60, y=L[k], name=f"SQI {name}", line=dict(color=col, width=2), row=4, col=1)
    fig.add_hline(y=nb.SQI_MIN, line=dict(color=STATE_COLORS["STRESS"], dash="dash", width=1.5), row=4, col=1)
    for res, row_i in ((sim_off, 1), (sim, 2)):
        for c in res["commands"]:
            if lo * 60 <= c["t"] <= hi * 60 and c["cmd"] in ("calm_start", "check_fit", "fit_ok"):
                fig.add_vline(x=c["t"] / 60, line=dict(color=CMD_STYLE[c["cmd"]][1], width=2.5), row=row_i, col=1)
                fig.add_annotation(x=c["t"] / 60, y=0, yref=f"y{row_i}" if row_i > 1 else "y", text=cmd_short(c),
                                   showarrow=False, xanchor="left", font=dict(color="#fff", size=12),
                                   bgcolor=CMD_STYLE[c["cmd"]][1], row=row_i, col=1)
    fig.add_vrect(x0=a_min, x1=b_min, fillcolor=ALERT_COLOR, opacity=0.13, line_width=0)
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
        col = STATE_COLORS["FOCUSED"] if audio else STATE_COLORS["DISTRACTED"]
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

    lv, ln = sim["learner_value"], sim["learner_n"]
    best = max(lv, key=lv.get)
    rows = "".join(
        f'<div style="display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid rgba(20,22,28,.07)">'
        f'<span>{"🏆 " if a == best else ""}{variant_name(a)} <small style="color:#78909C">({T("pe_tries", n=ln[a])})</small></span>'
        f'<b class="nb-ltr">{lv[a]:+.2f}</b></div>' for a in lv)
    html(f'<div class="nb-panel"><div class="nb-section" style="margin-top:0;font-size:1.2rem">{T("pe_best_t")}</div>'
         f'<div style="font-size:1.8rem;font-weight:800;color:#4C8DFF;margin:.3rem 0">🏆 {variant_name(best)}</div>'
         f'{rows}</div>')

    html(f'<div class="nb-section">{T("pe_rec_t")}</div>')
    rs = next((c for c in cmds if c["cmd"] == "recovery_start"), None)
    re_ = next((c for c in cmds if c["cmd"] == "recovery_end"), None)
    if rs and rc:
        st.markdown(T("pe_rec_intro", base=dur_text((rc[0]["t"] - rs["t"]) / 60)))
    ext = {c["t"]: c for c in cmds if c["cmd"] == "recovery_extend"}
    items = []
    for c in rc:
        ok = c["recovered"]
        e = ext.get(c["t"])
        status = T("pe_recovered") if ok else (T("pe_extended", **dur_kw(e["extra_min"])) if e else T("pe_extended", dur="", dur_l=""))
        col = STATE_COLORS["CALM"] if ok else RECOVERY_COLOR
        items.append(card(T("pe_check", t=ltr(mmss(c["t"]))), status,
                          f'{T("pe_z_rmssd")}: {num(c["z_rmssd"], "+.2f")}<br>{T("pe_z_alpha")}: {num(c["z_alpha"], "+.2f")}'
                          f'<br>{T("pe_score")}: {num(c["stress_score"], ".2f")}', col))
    if items:
        cards_row(items)
    if re_:
        st.markdown(f"**{T('pe_total', **dur_kw(re_['minutes']))}**")
    if rc:
        x = [mmss(c["t"]) for c in rc]
        fig = go.Figure()
        fig.add_scatter(x=x, y=[c["z_rmssd"] for c in rc], name=T("pe_z_rmssd"), mode="lines+markers",
                        line=dict(color=STATE_COLORS["FOCUSED"], width=3), marker=dict(size=12))
        fig.add_scatter(x=x, y=[c["z_alpha"] for c in rc], name=T("pe_z_alpha"), mode="lines+markers",
                        line=dict(color=STATE_COLORS["CALM"], width=3), marker=dict(size=12, symbol="square"))
        fig.add_scatter(x=x, y=[c["stress_score"] for c in rc], name=T("pe_score"), mode="lines+markers",
                        line=dict(color=INK, width=2, dash="dot"), marker=dict(size=10))
        for xi, c in zip(x, rc):
            fig.add_annotation(x=xi, y=max(c["z_rmssd"], c["z_alpha"], c["stress_score"]) + 0.25,
                               text="✓" if c["recovered"] else "+", showarrow=False,
                               font=dict(size=22, color=STATE_COLORS["CALM"] if c["recovered"] else RECOVERY_COLOR))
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
        card(T("va_hr"), ltr(f'{real["hr_mae_bpm"]}') + f' <small>{T("unit_bpm")}</small>', T("va_hr_sub"), STATE_COLORS["DISTRACTED"]),
        card(T("va_rmssd"), ltr(f'{real["rmssd_mae_ms"]}') + f' <small>{T("unit_ms")}</small>', T("va_rmssd_sub"), STATE_COLORS["FOCUSED"]),
        card(T("va_rmssd5"), ltr(f'{real["rmssd_5min_ppg_ms"]} / {real["rmssd_5min_ecg_ms"]}') + f' <small>{T("unit_ms")}</small>',
             T("va_rmssd5_sub"), CALIB_COLOR),
    ])
    fig_image(FIG_DIR / "1_real_ppg_vs_ecg.png", "va_fig1_t")

    s = real.get("sqi_test", {})
    if s:
        html(f'<div class="nb-section">{T("va_sqi_t")}</div>')
        st.caption(T("va_sqi_note"))
        cards_row([
            card(T("va_flagged"), ltr(f'{s["beats_in_artifacts_flagged_bad"]:.0%}'), "", STATE_COLORS["CALM"]),
            card(T("va_wrong"), ltr(f'{s["clean_beats_wrongly_flagged_bad"]:.0%}'), "", STATE_COLORS["CALM"]),
            card(T("va_err_hr"), ltr(f'{s["hr_mae_without_sqi_bpm"]} → {s["hr_mae_with_sqi_bpm"]}'), T("m_slip_sub"), STATE_COLORS["FOCUSED"]),
            card(T("va_err_rmssd"), ltr(f'{s["rmssd_mae_without_sqi_ms"]} → {s["rmssd_mae_with_sqi_ms"]}'), T("m_slip_sub"), STATE_COLORS["FOCUSED"]),
            card(T("va_kept"), ltr(s["windows_kept_with_sqi"]), "", CALIB_COLOR),
        ])
        if True:
            labels = [T("va_err_hr"), T("va_err_rmssd")]
            fig = go.Figure()
            fig.add_bar(x=labels, y=[s["hr_mae_without_sqi_bpm"], s["rmssd_mae_without_sqi_ms"]], name=T("without_sqi"),
                        marker_color=STATE_COLORS["STRESS"], text=[s["hr_mae_without_sqi_bpm"], s["rmssd_mae_without_sqi_ms"]],
                        textposition="outside")
            fig.add_bar(x=labels, y=[s["hr_mae_with_sqi_bpm"], s["rmssd_mae_with_sqi_ms"]], name=T("with_sqi"),
                        marker_color=STATE_COLORS["CALM"], text=[s["hr_mae_with_sqi_bpm"], s["rmssd_mae_with_sqi_ms"]],
                        textposition="outside")
            base_layout(fig, 360, T("va_bar_t"))
            show(fig, "va_bar")

    wl = summary.get("window_level")
    if wl:
        html(f'<div class="nb-section">{T("va_window_t")}</div>')
        st.markdown(T("va_window_note", step=nb.STEP_S, acc=wl["agreement_with_virtual_truth"]))
        cards_row([card(state_name(k), ltr(f"{v:.0%}"), "", STATE_COLORS[k])
                   for k, v in wl["per_state_recall"].items()])


# =============================================================================
# Page 7: Honesty note
# =============================================================================
def page_honesty(summary: dict):
    html(f'<div class="nb-section" style="margin-top:.4rem">{T("ho_t")}</div>')
    html(f'<div class="nb-honest" style="--c:{STATE_COLORS["DISTRACTED"]}">'
         f'<h3>🧪 {T("ho_sim_t")}</h3><p>{md_bold(T("ho_sim"))}</p></div>')
    html(f'<div class="nb-honest" style="--c:{STATE_COLORS["CALM"]}">'
         f'<h3>📈 {T("ho_real_t")}</h3><p>{md_bold(T("ho_real"))}</p></div>')
    html(f'<div class="nb-honest" style="--c:{STATE_COLORS["FOCUSED"]}">'
         f'<h3>🧭 {T("ho_clues_t")}</h3><p>{T("ho_clues")}</p></div>')
    html(f'<div class="nb-honest" style="--c:{RECOVERY_COLOR}">'
         f'<h3>🔒 {T("ho_safe_t")}</h3><p>{T("ho_safe")}</p></div>')
    wl = summary.get("window_level")
    if wl:
        html(f'<div class="nb-section">{T("ho_next_t")}</div>')
        cards_row([
            card(T("ho_next_agree"), ltr(f'{wl["agreement_with_virtual_truth"]:.0%}'), T("ho_next_agree_sub"), STATE_COLORS["DISTRACTED"]),
            card(T("ho_next_art"), ltr(f'{wl["mean_fraction_of_signal_rejected_as_artifact"]:.0%}'), T("ho_next_art_sub"), ALERT_COLOR),
            card(T("ho_next_focus"), ltr(f'{wl["per_state_recall"]["FOCUSED"]:.0%}'), T("ho_next_focus_sub"), STATE_COLORS["FOCUSED"]),
        ])
    html(f'<div class="nb-honest" style="--c:{STATE_COLORS["STRESS"]}">'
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

    page = st.session_state.get("page", "live")
    if page == "sqi":
        page_sqi(sim, sim_off, summary)
    elif page == "personal":
        page_personal(sim)
    elif page == "valid":
        page_valid(real, real_live, summary)
    elif page == "honesty":
        page_honesty(summary)
    else:
        page_live(sim)

main()
