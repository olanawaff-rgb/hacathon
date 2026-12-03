"""
All user-facing text of the BASIRA (بصيرة) dashboard, in English and Arabic.

Every label, title, alert, tooltip and explanation lives in STRINGS.
`app.py` never hard-codes visible text; it calls `tr(key, lang, **values)`.
Placeholders such as {value} are filled with numbers that come from
`neuroband_analysis.py` or `figures/summary.json`.
"""

from __future__ import annotations

LANGS = ("ar", "en")

STRINGS: dict[str, dict[str, str]] = {
    # ------------------------------------------------------------------ app
    "app_title": {"en": "BASIRA", "ar": "بصيرة BASIRA"},
    "brand_short": {"en": "BASIRA", "ar": "بصيرة"},
    "app_tagline": {
        "en": "A headband that reads your brain and heart, and helps you stay calm and focused while you study",
        "ar": "حزام رأس يقرأ إشارات دماغك وقلبك ويساعدك على الهدوء والتركيز أثناء المذاكرة",
    },
    "lang_label": {"en": "Language", "ar": "اللغة"},
    "present_label": {"en": "Presentation mode", "ar": "وضع العرض"},
    "present_help": {
        "en": "Hides the sidebar and enlarges text and charts for the projector",
        "ar": "يخفي الشريط الجانبي ويكبّر النصوص والرسوم لشاشة العرض",
    },
    "nav_label": {"en": "Section", "ar": "القسم"},
    "loading": {
        "en": "Running the BASIRA pipeline (first start only, then cached)…",
        "ar": "جارٍ تشغيل خوارزمية بصيرة (في أول تشغيل فقط، ثم تُحفظ النتائج)…",
    },
    "loading_real": {
        "en": "Re-checking the PPG detector on the real NeuroKit2 recording…",
        "ar": "جارٍ إعادة اختبار كاشف النبض على تسجيل NeuroKit2 الحقيقي…",
    },

    # ---------------------------------------------------------------- pages
    "nav_overview": {"en": "Overview", "ar": "نظرة عامة"},
    "nav_live": {"en": "Live session", "ar": "الجلسة المباشرة"},
    "nav_alerts": {"en": "Alerts & commands", "ar": "التنبيهات والأوامر"},
    "nav_sqi": {"en": "Signal quality", "ar": "جودة الإشارة"},
    "nav_personal": {"en": "Personalisation & recovery", "ar": "التخصيص والاستشفاء"},
    "nav_valid": {"en": "Validation", "ar": "التحقق"},
    "nav_honesty": {"en": "Honesty note", "ar": "ملاحظة الشفافية"},

    # -------------------------------------------------------------- sidebar
    "sb_about": {"en": "About this demo", "ar": "عن هذا العرض"},
    "sb_about_body": {
        "en": "Every number on these pages is computed by `neuroband_analysis.py` or read from `summary.json`. Nothing is typed in by hand.",
        "ar": "كل رقم في هذه الصفحات تحسبه `neuroband_analysis.py` أو يُقرأ من `summary.json`، ولا يوجد رقم مكتوب يدويًا.",
    },
    "sb_sources": {"en": "Data sources", "ar": "مصادر البيانات"},
    "sb_sim": {
        "en": "Closed loop: virtual user, {n} windows of {step:g} s ({minutes:.1f} min), cached",
        "ar": "الحلقة المغلقة: مستخدم افتراضي، {n} نافذة كل منها {step:g} ث ({minutes:.1f} دقيقة)، محفوظة مسبقًا",
    },
    "sb_real_live": {
        "en": "Real PPG vs ECG: recomputed now from the NeuroKit2 recording",
        "ar": "النبض الضوئي مقابل تخطيط القلب: أُعيد حسابه الآن من تسجيل NeuroKit2",
    },
    "sb_real_file": {
        "en": "Real PPG vs ECG: download unavailable, values from summary.json",
        "ar": "النبض الضوئي مقابل تخطيط القلب: التنزيل غير متاح، القيم من summary.json",
    },
    "sb_run": {"en": "Run", "ar": "التشغيل"},
    "sb_tip": {
        "en": "Tip: add ?lang=en or ?lang=ar and &present=1 to the URL to open the dashboard ready for the stage.",
        "ar": "نصيحة: أضف ?lang=ar أو ?lang=en و&present=1 إلى الرابط ليفتح العرض جاهزًا للمسرح.",
    },

    # --------------------------------------------------------------- states
    "state_CALM": {"en": "Calm", "ar": "هادئ"},
    "state_FOCUSED": {"en": "Focused", "ar": "مركّز"},
    "state_DISTRACTED": {"en": "Distracted", "ar": "مشتّت"},
    "state_STRESS": {"en": "Stressed", "ar": "متوتر"},
    "state_CALIB": {"en": "Calibrating", "ar": "معايرة"},
    "state_desc_CALM": {
        "en": "Relaxed and close to your personal baseline.",
        "ar": "مسترخٍ وقريب من خط الأساس الخاص بك.",
    },
    "state_desc_FOCUSED": {
        "en": "Beta power up, theta/beta ratio low: attention on the task.",
        "ar": "قدرة بيتا مرتفعة ونسبة ثيتا/بيتا منخفضة: الانتباه على المهمة.",
    },
    "state_desc_DISTRACTED": {
        "en": "Theta/beta ratio high: the mind is wandering.",
        "ar": "نسبة ثيتا/بيتا مرتفعة: الذهن شارد.",
    },
    "state_desc_STRESS": {
        "en": "Brain and heart agree: beta up, alpha down, heart rate up, HRV down.",
        "ar": "الدماغ والقلب يتّفقان: بيتا ↑ وألفا ↓ ومعدل النبض ↑ وتقلّب النبض ↓.",
    },
    "state_action_CALM": {"en": "Device: keeps monitoring", "ar": "الجهاز: يستمر في المراقبة"},
    "state_action_FOCUSED": {"en": "Device: stays quiet, protects focus", "ar": "الجهاز: يبقى صامتًا ويحمي التركيز"},
    "state_action_DISTRACTED": {"en": "Device: one gentle haptic nudge", "ar": "الجهاز: اهتزازة تنبيه لطيفة واحدة"},
    "state_action_STRESS": {"en": "Device: guided calm breathing", "ar": "الجهاز: جلسة تنفّس موجّهة للتهدئة"},

    # ---------------------------------------------------------------- modes
    "mode_label": {"en": "Mode", "ar": "الوضع"},
    "mode_MONITOR": {"en": "Monitoring", "ar": "مراقبة"},
    "mode_CALM_SESSION": {"en": "Calm session", "ar": "جلسة تهدئة"},
    "mode_RECOVERY": {"en": "Recovery", "ar": "استشفاء"},
    "mode_CALIBRATION": {"en": "Calibration", "ar": "معايرة"},

    # ------------------------------------------------------------- overview
    "ov_problem_t": {"en": "The problem", "ar": "المشكلة"},
    "ov_problem": {
        "en": "Students lose hours of study time to stress and mind-wandering, and usually notice only afterwards. "
              "Exam stress raises heart rate, lowers heart-rate variability and shifts brain rhythms; "
              "distraction shows up as a higher theta/beta ratio. Nobody measures this in the moment, "
              "so nobody can act on it in the moment.",
        "ar": "يخسر الطلاب ساعات من وقت المذاكرة بسبب التوتر وشرود الذهن، وغالبًا لا ينتبهون لذلك إلا بعد فوات الأوان. "
              "يرفع توتر الامتحان معدل نبض القلب ويخفض تقلّبه ويغيّر إيقاعات الدماغ، "
              "بينما يظهر التشتّت في ارتفاع نسبة ثيتا إلى بيتا. لا أحد يقيس ذلك لحظة حدوثه، "
              "ولذلك لا أحد يستطيع التصرّف في اللحظة المناسبة.",
    },
    "ov_solution_t": {"en": "The solution in one line", "ar": "الحل في سطر واحد"},
    "ov_solution": {
        "en": "A headband that reads frontal EEG and heart signals, recognises your state every {step:g} seconds, "
              "responds right away with breathing, a gentle vibration or a recovery session, and then checks that it worked.",
        "ar": "حزام رأس يقرأ إشارات الدماغ الأمامية ونبض القلب، ويتعرّف على حالتك كل {step:g} ثانية، "
              "ويستجيب فورًا بتمرين تنفّس أو اهتزازة لطيفة أو جلسة استشفاء، ثم يتحقّق من أن الاستجابة نجحت.",
    },
    "ov_states_t": {"en": "Four states, one colour each", "ar": "أربع حالات، لكل حالة لونها"},
    "ov_how_t": {"en": "How it works", "ar": "كيف يعمل"},
    "ov_step1": {
        "en": "Clean: band-pass 0.5–45 Hz, {mains:g} Hz notch, blink and motion rejection with the IMU",
        "ar": "التنقية: مرشّح تمرير 0.5–45 هرتز، وحذف ضجيج الكهرباء {mains:g} هرتز، واستبعاد الرمش والحركة بمستشعر الحركة",
    },
    "ov_step2": {
        "en": "Features: theta / alpha / beta power, theta/beta ratio, heart rate, HRV (RMSSD)",
        "ar": "الخصائص: قدرة ثيتا وألفا وبيتا، ونسبة ثيتا/بيتا، ومعدل النبض، وتقلّب النبض (RMSSD)",
    },
    "ov_step3": {
        "en": "Personal calibration: {calib:g} minutes, then every feature becomes a z-score for this user",
        "ar": "معايرة شخصية: {calib:g} دقائق، ثم تتحوّل كل خاصية إلى درجة معيارية لهذا المستخدم",
    },
    "ov_step4": {
        "en": "Signal quality index per electrode and per heartbeat; below {sqi_min:g} no decision is made",
        "ar": "مؤشر جودة الإشارة لكل قطب ولكل نبضة؛ إذا قلّ عن {sqi_min:g} لا يُتّخذ أي قرار",
    },
    "ov_step5": {
        "en": "State every {step:g} s: calm, focused, distracted or stressed",
        "ar": "تحديد الحالة كل {step:g} ث: هادئ أو مركّز أو مشتّت أو متوتر",
    },
    "ov_step6": {
        "en": "Closed loop: intervene, measure the effect, learn what works for this user",
        "ar": "حلقة مغلقة: يتدخّل الجهاز ويقيس الأثر ويتعلّم ما يناسب هذا المستخدم",
    },
    "ov_arch_t": {"en": "System architecture", "ar": "معمارية النظام"},
    "ov_arch_missing": {
        "en": "system_architecture.png was not found next to app.py.",
        "ar": "لم يُعثر على الملف system_architecture.png بجانب app.py.",
    },
    "ov_numbers_t": {"en": "Key results", "ar": "أهم النتائج"},
    "ov_numbers_src": {
        "en": "From summary.json. The real-data numbers come from a real recording; the closed-loop numbers come from the virtual user.",
        "ar": "من الملف summary.json. أرقام البيانات الحقيقية من تسجيل حقيقي، وأرقام الحلقة المغلقة من المستخدم الافتراضي.",
    },
    "m_hr_err": {"en": "Heart-rate error vs ECG", "ar": "خطأ معدل النبض مقارنةً بتخطيط القلب"},
    "m_hr_err_sub": {"en": "real recording, mean absolute error", "ar": "تسجيل حقيقي، متوسط الخطأ المطلق"},
    "m_stress": {"en": "Stress episodes detected", "ar": "نوبات التوتر المكتشفة"},
    "m_stress_sub": {"en": "detected after {delays}", "ar": "اكتُشفت بعد {delays}"},
    "m_wander": {"en": "Mind-wandering noticed after", "ar": "اكتشاف شرود الذهن بعد"},
    "m_wander_sub": {"en": "{n} focus nudges during the episode", "ar": "{n} تنبيهات تركيز أثناء الشرود"},
    "m_false_calm": {"en": "Calm sessions outside stress", "ar": "جلسات تهدئة خارج فترات التوتر"},
    "m_false_calm_sub": {"en": "no false alarms", "ar": "لا إنذارات خاطئة"},
    "m_slip": {"en": "False stress windows when the band slips", "ar": "نوافذ توتر خاطئة عند انزلاق الحزام"},
    "m_slip_sub": {"en": "without SQI → with SQI", "ar": "بدون مؤشر الجودة ← مع مؤشر الجودة"},
    "m_sqi": {"en": "Mean signal quality", "ar": "متوسط جودة الإشارة"},
    "m_sqi_sub": {"en": "{frac:.0%} of windows below threshold", "ar": "{frac:.0%} من النوافذ تحت الحد"},
    "m_cmds": {"en": "Device commands sent", "ar": "أوامر أُرسلت إلى الجهاز"},
    "m_cmds_sub": {"en": "in one {minutes:.0f}-minute session", "ar": "في جلسة واحدة مدتها {minutes:.0f} دقيقة"},
    "m_best": {"en": "Best calming variant learned", "ar": "أفضل أسلوب تهدئة تعلّمه الجهاز"},
    "m_best_sub": {"en": "learned value {v:+.2f} z/min", "ar": "القيمة المتعلَّمة {v:+.2f} z/دقيقة"},

    # ----------------------------------------------------------- live page
    "live_t": {"en": "Live session replay", "ar": "إعادة تشغيل الجلسة مباشرة"},
    "live_intro": {
        "en": "A {minutes:.0f}-minute study session with a virtual user, replayed window by window exactly as the headband computed it.",
        "ar": "جلسة مذاكرة مدتها {minutes:.0f} دقيقة مع مستخدم افتراضي، تُعاد نافذةً بنافذة كما حسبها الحزام تمامًا.",
    },
    "play": {"en": "Play", "ar": "تشغيل"},
    "pause": {"en": "Pause", "ar": "إيقاف مؤقت"},
    "restart": {"en": "Restart", "ar": "من البداية"},
    "speed": {"en": "Speed", "ar": "السرعة"},
    "speed_help": {
        "en": "1x is real time (one window every {step:g} s). 60x replays the whole session in about {fast:.0f} s.",
        "ar": "السرعة 1x هي الزمن الحقيقي (نافذة كل {step:g} ث). السرعة 60x تعيد الجلسة كاملة في نحو {fast:.0f} ث.",
    },
    "time": {"en": "Session time", "ar": "زمن الجلسة"},
    "time_help": {"en": "Drag to jump to any moment of the session", "ar": "اسحب للانتقال إلى أي لحظة في الجلسة"},
    "now_state": {"en": "Detected state", "ar": "الحالة المكتشفة"},
    "true_state": {"en": "True state (virtual user)", "ar": "الحالة الحقيقية (المستخدم الافتراضي)"},
    "true_state_help": {
        "en": "The simulator's hidden state, shown only so you can judge the headband. The device never sees it.",
        "ar": "الحالة المخفية في المحاكي، تُعرض فقط لتقييم أداء الحزام، والجهاز لا يراها أبدًا.",
    },
    "match": {"en": "matches", "ar": "مطابقة"},
    "nomatch": {"en": "differs", "ar": "غير مطابقة"},
    "no_decision": {
        "en": "No decision: signal quality too low, holding the last state",
        "ar": "لا قرار: جودة الإشارة منخفضة جدًا، يبقى الجهاز على الحالة السابقة",
    },
    "dropped": {
        "en": "{ch} electrode dropped, running on the other one",
        "ar": "استُبعد القطب {ch}، ويعمل الجهاز على القطب الآخر",
    },
    "readout_hr": {"en": "Heart rate", "ar": "معدل النبض"},
    "readout_rmssd": {"en": "HRV (RMSSD)", "ar": "تقلّب النبض (RMSSD)"},
    "readout_score": {"en": "Stress score", "ar": "مؤشر التوتر"},
    "headband_t": {"en": "Headband", "ar": "الحزام"},
    "led": {"en": "LED", "ar": "الضوء"},
    "haptic": {"en": "Vibration", "ar": "الاهتزاز"},
    "audio": {"en": "Audio", "ar": "الصوت"},
    "led_soft_white": {"en": "Soft white", "ar": "أبيض هادئ"},
    "led_amber": {"en": "Amber", "ar": "كهرماني"},
    "led_dim_purple": {"en": "Dim purple", "ar": "بنفسجي خافت"},
    "led_off": {"en": "Off", "ar": "مطفأ"},
    "hap_breath_6bpm": {"en": "Breathing rhythm, 6 breaths/min", "ar": "إيقاع تنفّس، 6 أنفاس في الدقيقة"},
    "hap_single_soft_pulse": {"en": "Single soft pulse", "ar": "نبضة خفيفة واحدة"},
    "hap_double_pulse": {"en": "Double pulse", "ar": "نبضتان متتاليتان"},
    "hap_none": {"en": "None", "ar": "لا يوجد"},
    "aud_calm_soundscape": {"en": "Calm soundscape", "ar": "أصوات هادئة"},
    "aud_guide": {"en": "Guided breathing audio", "ar": "صوت إرشاد التنفّس"},
    "aud_none": {"en": "Silent", "ar": "صامت"},
    "sqi_gauges_t": {"en": "Signal quality (SQI)", "ar": "جودة الإشارة (SQI)"},
    "sqi_overall": {"en": "Overall", "ar": "الإجمالي"},
    "gauge_help": {
        "en": "0 = unusable, 1 = clean. Red below {sqi_min:g}: that sensor is not trusted.",
        "ar": "0 = غير صالحة، 1 = نظيفة. اللون الأحمر تحت {sqi_min:g}: لا يُعتمد على هذا المستشعر.",
    },
    "strip_t": {"en": "Timeline: true vs detected state", "ar": "الخط الزمني: الحالة الحقيقية مقابل المكتشفة"},
    "strip_truth": {"en": "True", "ar": "الحقيقية"},
    "strip_detected": {"en": "Detected", "ar": "المكتشفة"},
    "ch_eeg_t": {"en": "Brain rhythms (relative power)", "ar": "إيقاعات الدماغ (القدرة النسبية)"},
    "ch_heart_t": {"en": "Heart: rate and variability", "ar": "القلب: المعدل والتقلّب"},
    "ch_stress_t": {"en": "Fused stress score (EEG + HRV) and device commands", "ar": "مؤشر التوتر المدمج (الدماغ + القلب) وأوامر الجهاز"},
    "alpha": {"en": "alpha", "ar": "ألفا"},
    "beta": {"en": "beta", "ar": "بيتا"},
    "tbr": {"en": "theta/beta", "ar": "ثيتا/بيتا"},
    "hr": {"en": "heart rate (bpm)", "ar": "معدل النبض (bpm)"},
    "rmssd": {"en": "HRV RMSSD (ms)", "ar": "تقلّب النبض RMSSD (ms)"},
    "stress_score": {"en": "stress score (z)", "ar": "مؤشر التوتر (z)"},
    "minutes_axis": {"en": "session time (min)", "ar": "زمن الجلسة (دقيقة)"},
    "rel_power": {"en": "relative power", "ar": "القدرة النسبية"},
    "now": {"en": "now", "ar": "الآن"},
    "end_reached": {"en": "End of session", "ar": "نهاية الجلسة"},

    # --------------------------------------------------------- commands
    "cmd_calibration_done": {"en": "Calibration done", "ar": "اكتملت المعايرة"},
    "cmd_focus_nudge": {"en": "Focus nudge", "ar": "تنبيه تركيز"},
    "cmd_calm_start": {"en": "Calm session start", "ar": "بدء جلسة تهدئة"},
    "cmd_calm_end": {"en": "Calm session end", "ar": "انتهاء جلسة تهدئة"},
    "cmd_check_fit": {"en": "Check fit", "ar": "عدّل وضع الحزام"},
    "cmd_fit_ok": {"en": "Fit OK", "ar": "الحزام سليم"},
    "cmd_recovery_start": {"en": "Recovery start", "ar": "بدء الاستشفاء"},
    "cmd_recovery_extend": {"en": "Recovery extended", "ar": "تمديد الاستشفاء"},
    "cmd_recovery_end": {"en": "Recovery end", "ar": "انتهاء الاستشفاء"},
    "short_calibration_done": {"en": "baseline ✓", "ar": "خط الأساس ✓"},
    "short_focus_nudge": {"en": "nudge", "ar": "تنبيه"},
    "short_calm_start": {"en": "calm ▶", "ar": "تهدئة ▶"},
    "short_calm_end": {"en": "■", "ar": "■"},
    "short_check_fit": {"en": "adjust band!", "ar": "عدّل الحزام!"},
    "short_fit_ok": {"en": "fit ok", "ar": "الحزام سليم"},
    "short_recovery_start": {"en": "recovery ▶", "ar": "استشفاء ▶"},
    "short_recovery_extend": {"en": "+{extra_min} min", "ar": "+{extra_min} د"},
    "short_recovery_end": {"en": "done ✓", "ar": "انتهى ✓"},
    "msg_calibration_done": {
        "en": "Personal calibration done, baseline saved. LED: soft white",
        "ar": "اكتملت المعايرة الشخصية وحُفظ خط الأساس. الضوء: أبيض هادئ",
    },
    "msg_focus_nudge": {
        "en": "Attention drifted: one gentle vibration to bring you back",
        "ar": "شرد الانتباه: اهتزازة لطيفة واحدة لإعادتك إلى المهمة",
    },
    "msg_calm_start": {
        "en": "Calm breathing session started ({variant})",
        "ar": "بدأت جلسة تنفّس للتهدئة ({variant})",
    },
    "msg_calm_end": {
        "en": "Calm session finished. Learned value of {variant}: {learned_value}",
        "ar": "انتهت جلسة التهدئة. القيمة المتعلَّمة لأسلوب {variant}: {learned_value}",
    },
    "msg_check_fit": {
        "en": "Adjust the headband: weak signal from {sensors}",
        "ar": "عدّل وضع الحزام: الإشارة ضعيفة من {sensors}",
    },
    "msg_fit_ok": {
        "en": "Headband fits again, the signal is clean",
        "ar": "الحزام في وضعه الصحيح والإشارة سليمة من جديد",
    },
    "msg_recovery_start": {
        "en": "Study session over: recovery started (breathing + calm soundscape, dim purple light)",
        "ar": "انتهت جلسة المذاكرة: بدأ الاستشفاء (تنفّس + أصوات هادئة + ضوء بنفسجي خافت)",
    },
    "msg_recovery_extend": {
        "en": "Recovery extended by {extra_min} min: {reason}",
        "ar": "مُدّد الاستشفاء {extra_min} دقيقة: {reason}",
    },
    "msg_recovery_end_ok": {
        "en": "Recovery complete after {minutes} min: HRV and EEG are back to baseline",
        "ar": "اكتمل الاستشفاء بعد {minutes} دقيقة: عاد تقلّب النبض وإشارات الدماغ إلى خط الأساس",
    },
    "msg_recovery_end_no": {
        "en": "Recovery stopped after {minutes} min without full return to baseline",
        "ar": "توقّف الاستشفاء بعد {minutes} دقيقة دون عودة كاملة إلى خط الأساس",
    },
    "reason_HRV/EEG not yet at baseline": {
        "en": "HRV and EEG are not yet back to baseline",
        "ar": "تقلّب النبض وإشارات الدماغ لم يعودا بعد إلى خط الأساس",
    },
    "variant_breath_haptic": {"en": "breathing + vibration", "ar": "تنفّس + اهتزاز"},
    "variant_breath_haptic_audio": {"en": "breathing + vibration + audio", "ar": "تنفّس + اهتزاز + صوت"},
    "sev_action": {"en": "Intervention", "ar": "تدخّل"},
    "sev_warning": {"en": "Warning", "ar": "تحذير"},
    "sev_notice": {"en": "Notice", "ar": "تنبيه"},
    "sev_info": {"en": "Info", "ar": "معلومة"},
    "list_sep": {"en": ", ", "ar": "، "},
    "and": {"en": " and ", "ar": " و"},
    "unit_s": {"en": "s", "ar": "ث"},
    "unit_min": {"en": "min", "ar": "دقيقة"},
    "unit_bpm": {"en": "bpm", "ar": "نبضة/دقيقة"},
    "unit_ms": {"en": "ms", "ar": "ملّي ثانية"},


    # ------------------------------------------------------ phone app page
    "nav_app": {"en": "📱 Phone app", "ar": "📱 تطبيق الجوال"},
    "app_t": {"en": "Companion phone app (concept)", "ar": "تطبيق الجوال المرافق (تصوّر مبدئي)"},
    "app_intro": {
        "en": "How the student would follow the same session on their phone. The screens are driven by the same replay clock as the Live session: press Play here or there. "
              "The headband sends only summaries over BLE; raw brain signals never leave the device.",
        "ar": "كيف سيتابع الطالب الجلسة نفسها على جواله. الشاشات تعمل على ساعة الإعادة نفسها في الجلسة المباشرة: اضغط تشغيل هنا أو هناك. "
              "يرسل الحزام ملخّصات فقط عبر BLE، ولا تغادر إشارات الدماغ الخام الجهاز.",
    },
    "app_concept": {
        "en": "Design concept for the judges: the app itself is not built yet. Every value on the screens comes from the replayed session.",
        "ar": "تصميم مفاهيمي للجنة: التطبيق نفسه لم يُبنَ بعد. كل قيمة على الشاشات تأتي من الجلسة المُعادة.",
    },
    "scr_home": {"en": "Home", "ar": "الرئيسية"},
    "scr_alerts": {"en": "Alerts", "ar": "التنبيهات"},
    "scr_report": {"en": "Report", "ar": "التقرير"},
    "ph_hello": {"en": "Study session", "ar": "جلسة المذاكرة"},
    "ph_now": {"en": "your state now", "ar": "حالتك الآن"},
    "ph_band_ok": {"en": "Headband connected · good signal", "ar": "الحزام متصل · الإشارة جيدة"},
    "ph_band_bad": {"en": "Weak signal · adjust the headband", "ar": "إشارة ضعيفة · عدّل وضع الحزام"},
    "ph_breathe": {"en": "Breathe with the vibration", "ar": "تنفّس مع إيقاع الاهتزاز"},
    "ph_calibrating": {"en": "Learning your personal baseline…", "ar": "يتعرّف على خط الأساس الخاص بك…"},
    "ph_focus_min": {"en": "focused", "ar": "تركيز"},
    "ph_stress_trend": {"en": "Stress, last 5 min", "ar": "التوتر في آخر 5 دقائق"},
    "ph_no_alerts": {"en": "No alerts yet", "ar": "لا توجد تنبيهات بعد"},
    "ph_report_t": {"en": "Session so far", "ar": "الجلسة حتى الآن"},
    "ph_time_in_state": {"en": "Time in each state", "ar": "الوقت في كل حالة"},
    "ph_calm_sessions": {"en": "calm sessions", "ar": "جلسات تهدئة"},
    "ph_nudges": {"en": "focus nudges", "ar": "تنبيهات تركيز"},
    "ph_fit": {"en": "fit alerts", "ar": "تنبيهات الحزام"},
    "ph_learned": {"en": "What calms you best", "ar": "ما يهدّئك أكثر"},
    "ph_learning": {"en": "Still learning, no calm session yet", "ar": "ما زال يتعلّم، لا توجد جلسة تهدئة بعد"},
    "ph_recovery_t": {"en": "Recovery", "ar": "الاستشفاء"},
    "ph_rec_running": {"en": "In progress", "ar": "جارٍ الآن"},
    "ph_rec_done": {"en": "Back to baseline ✓", "ar": "عدت إلى خط الأساس ✓"},
    "ph_rec_wait": {"en": "Starts when you finish studying", "ar": "يبدأ عند انتهاء المذاكرة"},
    # --------------------------------------------------------- alerts page
    "al_t": {"en": "Alerts & device commands", "ar": "التنبيهات وأوامر الجهاز"},
    "al_intro": {
        "en": "Every command the headband sent during the session, in time order ({n} in total). "
              "In the real prototype each one is a BLE write to the ESP32: haptic driver, LED and bone-conduction audio.",
        "ar": "كل أمر أرسله الحزام أثناء الجلسة بالترتيب الزمني ({n} أمرًا). "
              "في النموذج الحقيقي كل أمر هو رسالة BLE إلى المتحكّم ESP32: محرّك الاهتزاز والضوء وسمّاعة التوصيل العظمي.",
    },
    "al_filter": {"en": "Filter by type", "ar": "التصفية حسب النوع"},
    "al_count": {"en": "Showing {k} of {n} commands", "ar": "عرض {k} من {n} أمرًا"},
    "al_toast_t": {"en": "Pop-up alerts during the live replay", "ar": "التنبيهات المنبثقة أثناء التشغيل المباشر"},
    "al_toast_body": {
        "en": "While the Live session plays, each command also appears as a pop-up in the corner of the screen, at the moment the headband sent it.",
        "ar": "أثناء تشغيل الجلسة المباشرة يظهر كل أمر أيضًا كتنبيه منبثق في زاوية الشاشة في لحظة إرساله من الحزام.",
    },
    "al_toast_btn": {"en": "Preview the pop-ups", "ar": "معاينة التنبيهات المنبثقة"},
    "al_raw": {"en": "Raw command", "ar": "الأمر الخام"},
    "al_none": {"en": "No command matches this filter.", "ar": "لا يوجد أمر يطابق هذا الاختيار."},

    # ------------------------------------------------------------ SQI page
    "sq_t": {"en": "Signal quality index (SQI)", "ar": "مؤشر جودة الإشارة (SQI)"},
    "sq_what_t": {"en": "What is it, in simple words?", "ar": "ما هو بكلمات بسيطة؟"},
    "sq_what": {
        "en": "A headband slides, an electrode dries out, a sensor lifts off the skin. Before trusting a single number, "
              "BASIRA asks: “does this signal still look like a brain and a heart?” Every {step:g}-second window gets a score from 0 (unusable) to 1 (clean).",
        "ar": "قد ينزلق الحزام أو يجفّ أحد الأقطاب أو يرتفع المستشعر عن الجلد. قبل أن يثق نظام بصيرة بأي رقم يسأل: "
              "«هل ما زالت هذه الإشارة تشبه إشارة دماغ وقلب حقيقيين؟» تحصل كل نافذة مدتها {step:g} ث على درجة من 0 (غير صالحة) إلى 1 (نظيفة).",
    },
    "sq_eeg": {
        "en": "**EEG, per electrode:** mains hum (a loose electrode picks up {mains:g} Hz), muscle tension (30–45 Hz), flat or saturated signal, and the share rejected for blinks and motion.",
        "ar": "**إشارة الدماغ لكل قطب:** ضجيج الكهرباء (القطب غير الملامس يلتقط {mains:g} هرتز)، وشدّ العضلات (30–45 هرتز)، والإشارة المسطّحة أو المشبعة، ونسبة ما استُبعد بسبب الرمش والحركة.",
    },
    "sq_ppg": {
        "en": "**Pulse (PPG), per heartbeat:** each beat is compared with your own pulse shape. A beat counts as clean when the correlation is at least {corr:g}.",
        "ar": "**النبض الضوئي (PPG) لكل نبضة:** تُقارن كل نبضة بشكل نبضك المعتاد، وتُعدّ النبضة نظيفة إذا كان الارتباط {corr:g} على الأقل.",
    },
    "sq_rules_t": {"en": "What the SQI controls", "ar": "ما الذي يتحكّم فيه المؤشر"},
    "sq_rule1": {"en": "Below {sqi_min:g}: no state decision is made.", "ar": "تحت {sqi_min:g}: لا يُتّخذ قرار بشأن الحالة."},
    "sq_rule2": {"en": "A bad electrode is dropped; the device continues on the good one.", "ar": "يُستبعد القطب الرديء ويستمر الجهاز على القطب السليم."},
    "sq_rule3": {"en": "Calibration only learns from windows with SQI ≥ {calib:g}.", "ar": "لا تتعلّم المعايرة إلا من نوافذ جودتها {calib:g} أو أكثر."},
    "sq_rule4": {"en": "The learner ignores calming episodes it could not measure.", "ar": "يتجاهل نظام التعلّم جلسات التهدئة التي لم يستطع قياسها."},
    "sq_rule5": {
        "en": "After {sec:g} s of bad signal the device sends “check fit”: amber LED + double vibration.",
        "ar": "بعد {sec:g} ث من الإشارة الرديئة يرسل الجهاز «عدّل وضع الحزام»: ضوء كهرماني + اهتزازتان.",
    },
    "sq_cmp_t": {
        "en": "The headband slips ({a:g}–{b:g} min): same session, with vs without SQI",
        "ar": "انزلاق الحزام ({a:g}–{b:g} دقيقة): الجلسة نفسها مع مؤشر الجودة وبدونه",
    },
    "sq_cmp_intro": {
        "en": "AF8 loses contact and the pulse sensor lifts off the skin. The user is actually focused, not stressed.",
        "ar": "يفقد القطب AF8 تلامسه ويرتفع مستشعر النبض عن الجلد. المستخدم في الحقيقة مركّز وليس متوترًا.",
    },
    "without_sqi": {"en": "Without SQI", "ar": "بدون مؤشر الجودة"},
    "with_sqi": {"en": "With SQI", "ar": "مع مؤشر الجودة"},
    "sq_false_stress": {"en": "False stress windows", "ar": "نوافذ توتر خاطئة"},
    "sq_of_windows": {"en": "of {n} windows", "ar": "من {n} نافذة"},
    "sq_max_hr": {"en": "Maximum heart rate read", "ar": "أعلى معدل نبض مقروء"},
    "sq_false_calm": {"en": "False calm sessions", "ar": "جلسات تهدئة خاطئة"},
    "sq_fit_alerts": {"en": "“Check fit” alerts", "ar": "تنبيهات «عدّل وضع الحزام»"},
    "sq_learner_t": {"en": "What the learner believes afterwards", "ar": "ما يعتقده نظام التعلّم بعد ذلك"},
    "sq_learner_body": {
        "en": "Learned value of each calming variant (stress drop per minute). Without SQI the false calm session corrupts it.",
        "ar": "القيمة المتعلَّمة لكل أسلوب تهدئة (انخفاض التوتر في الدقيقة). بدون مؤشر الجودة تُفسدها جلسة التهدئة الخاطئة.",
    },
    "sq_chart_t": {"en": "Interactive: the slip, window by window", "ar": "تفاعلي: الانزلاق نافذةً بنافذة"},
    "sq_slip_label": {"en": "headband slipped", "ar": "انزلق الحزام"},
    "sq_state_without": {"en": "state, no SQI", "ar": "الحالة بدون مؤشر"},
    "sq_state_with": {"en": "state, with SQI", "ar": "الحالة مع المؤشر"},
    "sq_hr_without": {"en": "heart rate, no SQI", "ar": "النبض بدون مؤشر"},
    "sq_hr_with": {"en": "heart rate, with SQI", "ar": "النبض مع المؤشر"},
    "sq_quality": {"en": "quality (with SQI)", "ar": "الجودة (مع المؤشر)"},
    "sq_fig6_t": {"en": "Figure 6: SQI on real PPG with added motion artifacts", "ar": "الشكل 6: مؤشر الجودة على نبض حقيقي مع تشويش حركة مضاف"},
    "sq_fig7_t": {"en": "Figure 7: same session, same slip, with and without SQI", "ar": "الشكل 7: الجلسة نفسها والانزلاق نفسه مع مؤشر الجودة وبدونه"},
    "fig_missing": {
        "en": "Figure not found. Generate it with: python neuroband_analysis.py",
        "ar": "الشكل غير موجود. أنشئه بالأمر: python neuroband_analysis.py",
    },

    # ----------------------------------------------------- personalisation
    "pe_t": {"en": "Personalisation & recovery", "ar": "التخصيص والاستشفاء"},
    "pe_intro": {
        "en": "The device tries both calming variants and keeps the one that lowers this user's stress fastest. "
              "Reward = drop of the stress score per minute, measured {h:g} s after the start.",
        "ar": "يجرّب الجهاز أسلوبَي التهدئة ويحتفظ بالأسلوب الذي يخفض توتر هذا المستخدم أسرع. "
              "المكافأة = انخفاض مؤشر التوتر في الدقيقة، ويُقاس بعد {h:g} ث من البداية.",
    },
    "pe_episodes_t": {"en": "Calm episodes", "ar": "جلسات التهدئة"},
    "pe_episode": {"en": "Episode {i}", "ar": "الجلسة {i}"},
    "pe_start": {"en": "start", "ar": "البداية"},
    "pe_duration": {"en": "duration", "ar": "المدة"},
    "pe_before": {"en": "stress before", "ar": "التوتر قبل"},
    "pe_after": {"en": "after {h:g} s", "ar": "بعد {h:g} ث"},
    "pe_reward": {"en": "reward", "ar": "المكافأة"},
    "pe_lowsqi": {"en": "low-quality windows", "ar": "نوافذ منخفضة الجودة"},
    "pe_learned_yes": {"en": "learned from", "ar": "تعلّم منها"},
    "pe_learned_no": {"en": "ignored (could not measure)", "ar": "تُجوهلت (تعذّر القياس)"},
    "pe_reward_axis": {"en": "stress drop per minute (z)", "ar": "انخفاض التوتر في الدقيقة (z)"},
    "pe_best_t": {"en": "Learned best variant for this user", "ar": "أفضل أسلوب تعلّمه الجهاز لهذا المستخدم"},
    "pe_tries": {"en": "tried {n}×", "ar": "جُرّب {n} مرة"},
    "pe_rec_t": {"en": "Recovery checks itself before ending", "ar": "الاستشفاء يتحقّق من نفسه قبل أن ينتهي"},
    "pe_rec_intro": {
        "en": "After studying, the recovery session lasts {base:g} minutes and only ends when HRV and EEG are back to baseline; otherwise it extends itself.",
        "ar": "بعد المذاكرة تستمر جلسة الاستشفاء {base:g} دقائق ولا تنتهي إلا إذا عاد تقلّب النبض وإشارات الدماغ إلى خط الأساس، وإلا فإنها تمدّد نفسها.",
    },
    "pe_check": {"en": "Check at {t}", "ar": "فحص عند {t}"},
    "pe_recovered": {"en": "Recovered ✓", "ar": "تعافى ✓"},
    "pe_extended": {"en": "Not yet → extended +{m} min", "ar": "ليس بعد ← تمديد {m} دقيقة"},
    "pe_z_rmssd": {"en": "HRV vs baseline (z)", "ar": "تقلّب النبض مقارنةً بالأساس (z)"},
    "pe_z_alpha": {"en": "alpha vs baseline (z)", "ar": "ألفا مقارنةً بالأساس (z)"},
    "pe_score": {"en": "stress score", "ar": "مؤشر التوتر"},
    "pe_total": {"en": "Total recovery time: {m:g} min", "ar": "إجمالي وقت الاستشفاء: {m:g} دقيقة"},

    # --------------------------------------------------------- validation
    "va_t": {"en": "Validation on real data", "ar": "التحقق على بيانات حقيقية"},
    "va_intro": {
        "en": "Our PPG beat detector, the same code that runs on the headband, is tested on a real 5-minute recording with simultaneous ECG (NeuroKit2 sample). The ECG is the gold standard.",
        "ar": "اختُبر كاشف نبضات PPG، وهو نفس الكود الذي يعمل على الحزام، على تسجيل حقيقي مدته 5 دقائق مع تخطيط قلب متزامن (عيّنة NeuroKit2). تخطيط القلب هو المرجع الذهبي.",
    },
    "va_src_live": {"en": "Source: recomputed now from the real recording", "ar": "المصدر: أُعيد حسابه الآن من التسجيل الحقيقي"},
    "va_src_file": {"en": "Source: summary.json (download not available)", "ar": "المصدر: summary.json (التنزيل غير متاح)"},
    "va_ppg_t": {"en": "PPG vs ECG", "ar": "النبض الضوئي مقابل تخطيط القلب"},
    "va_hr": {"en": "Heart-rate error", "ar": "خطأ معدل النبض"},
    "va_hr_sub": {"en": "mean absolute, 60-s windows", "ar": "متوسط الخطأ المطلق، نوافذ 60 ث"},
    "va_rmssd": {"en": "RMSSD error per minute", "ar": "خطأ RMSSD لكل دقيقة"},
    "va_rmssd_sub": {"en": "mean absolute", "ar": "متوسط الخطأ المطلق"},
    "va_rmssd5": {"en": "RMSSD over 5 min", "ar": "RMSSD على 5 دقائق"},
    "va_rmssd5_sub": {"en": "PPG vs ECG", "ar": "النبض الضوئي مقابل تخطيط القلب"},
    "va_sqi_t": {"en": "SQI test: real PPG + added motion artifacts", "ar": "اختبار مؤشر الجودة: نبض حقيقي + تشويش حركة مضاف"},
    "va_sqi_note": {
        "en": "Honest label: real NeuroKit2 PPG with synthetic motion artifacts on 4 × 15 s; the ECG stays untouched as the reference.",
        "ar": "توضيح أمين: نبض NeuroKit2 حقيقي مع تشويش حركة اصطناعي على 4 مقاطع × 15 ث، ويبقى تخطيط القلب دون تعديل كمرجع.",
    },
    "va_flagged": {"en": "Corrupted beats caught", "ar": "النبضات المشوّهة التي اكتُشفت"},
    "va_wrong": {"en": "Clean beats wrongly rejected", "ar": "نبضات سليمة رُفضت خطأً"},
    "va_kept": {"en": "60-s windows kept", "ar": "نوافذ 60 ث المحتفظ بها"},
    "va_err_hr": {"en": "HR error (bpm)", "ar": "خطأ النبض (bpm)"},
    "va_err_rmssd": {"en": "RMSSD error (ms)", "ar": "خطأ RMSSD (ms)"},
    "va_bar_t": {"en": "Error vs ECG, without and with SQI", "ar": "الخطأ مقارنةً بتخطيط القلب، بدون مؤشر الجودة ومعه"},
    "va_fig1_t": {"en": "Figure 1: beat detection and HR / HRV vs ECG", "ar": "الشكل 1: اكتشاف النبضات ومعدل النبض وتقلّبه مقارنةً بتخطيط القلب"},
    "va_fig6_t": {"en": "Figure 6: beat-level SQI on the real PPG", "ar": "الشكل 6: مؤشر الجودة لكل نبضة على النبض الحقيقي"},
    "va_window_t": {"en": "Closed loop vs the virtual user's hidden state", "ar": "الحلقة المغلقة مقارنةً بالحالة المخفية للمستخدم الافتراضي"},
    "va_window_note": {
        "en": "Agreement per {step:g}-s window: {acc:.0%}. Transitions and fatigue blur the labels, so the event-level results (overview) matter more. Per-state recall:",
        "ar": "نسبة التطابق لكل نافذة {step:g} ث: {acc:.0%}. الانتقالات والإرهاق تجعل الحدود بين الحالات غير حادّة، لذا فنتائج مستوى الأحداث (في النظرة العامة) أهم. نسبة الاكتشاف لكل حالة:",
    },

    # ------------------------------------------------------------ honesty
    "ho_t": {"en": "Honesty note for the judges", "ar": "ملاحظة الشفافية للجنة التحكيم"},
    "ho_sim_t": {"en": "Simulated: the closed loop", "ar": "محاكاة: الحلقة المغلقة"},
    "ho_sim": {
        "en": "The EEG and PPG in the live session come from a **virtual user**: a simulator whose brain and heart react to the headband's interventions. "
              "It proves the pipeline and the loop logic work end to end in real time. **It is not a clinical validation.**",
        "ar": "إشارات الدماغ والنبض في الجلسة المباشرة تأتي من **مستخدم افتراضي**: محاكٍ يستجيب دماغه وقلبه لتدخّلات الحزام. "
              "هذا يثبت أن خطوات المعالجة ومنطق الحلقة يعملان من البداية إلى النهاية في الزمن الحقيقي. **وهو ليس تحققًا سريريًا.**",
    },
    "ho_real_t": {"en": "Real: part 1", "ar": "حقيقي: الجزء الأول"},
    "ho_real": {
        "en": "The PPG-vs-ECG check uses a **real recording** (NeuroKit2 resting sample with simultaneous ECG and PPG). "
              "The SQI test adds synthetic motion artifacts to that real PPG, and says so.",
        "ar": "اختبار النبض الضوئي مقابل تخطيط القلب يستخدم **تسجيلًا حقيقيًا** (عيّنة NeuroKit2 أثناء الراحة مع تخطيط قلب ونبض ضوئي متزامنين). "
              "ويضيف اختبار مؤشر الجودة تشويش حركة اصطناعيًا إلى ذلك النبض الحقيقي، مع التصريح بذلك.",
    },
    "ho_muse_t": {"en": "Next: a real headband", "ar": "الخطوة التالية: حزام حقيقي"},
    "ho_muse": {
        "en": "A real Muse recording (Mind Monitor CSV export) can be replayed through the same signal pipeline:",
        "ar": "يمكن تمرير تسجيل حقيقي من حزام Muse (ملف CSV من تطبيق Mind Monitor) عبر خطوات المعالجة نفسها:",
    },
    "ho_numbers": {
        "en": "Every number in this dashboard is produced by neuroband_analysis.py or read from summary.json.",
        "ar": "كل رقم في هذه اللوحة تنتجه neuroband_analysis.py أو يُقرأ من summary.json.",
    },
}


def tr(key: str, lang: str, **values) -> str:
    """Translated text for `key`, with {placeholders} filled from `values`."""
    entry = STRINGS.get(key)
    if entry is None:
        raise KeyError(f"missing i18n key: {key}")
    text = entry[lang]
    return text.format(**values) if values else text


def has(key: str) -> bool:
    return key in STRINGS
