"""
main.py
Dual-Login Web Dashboard (Streamlit)
====================================

Run:   streamlit run main.py

Pipeline per student:  webcam frame -> ivp_processor (IVP + FaceMesh features + telemetry)
                       -> ml_inference (DAiSEE affect + gaze-away anomaly)
                       -> agentic_ai (STM / SQLite LTM / reasoning / tools)
                       -> Student dashboard (copilot nudges) + Teacher dashboard (alerts, incidents)

Two portals (role chosen at login):
  * Student        : live video with state overlay, real-time engagement score, personal
                     timeline, AI Copilot nudges / break suggestions, session summary.
  * Teacher/Proctor: live room analytics, cohort-confusion pacing alerts, proctoring incident
                     log with snapshots + ~10 s clips, session-mode control, simulated classroom.

All sessions share ONE agent instance (st.cache_resource), so a student in one browser tab is
visible to a teacher in another - as long as both connect to the same Streamlit server process.

DEMO AUTH ONLY: accounts below are for demonstration. Replace `authenticate()` with a real
identity provider (SSO / OAuth) before any real deployment.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from datetime import datetime
from functools import partial
from typing import Optional

# On Windows, MediaPipe's native bindings must load before pandas/pyarrow to avoid DLL conflicts.
try:
    import mediapipe as _mp  # noqa: F401
except ImportError:
    pass

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from agentic_ai import AgentConfig, AgenticAI, CohortSimulator
from ivp_processor import IVPProcessor, draw_state_overlay
from ml_inference import InferenceEngine

try:
    import av
    from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, WebRtcMode, webrtc_streamer
    HAS_WEBRTC = True
except ImportError:  # app still works (snapshot mode + teacher view)
    HAS_WEBRTC = False

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
ANALYSIS_INTERVAL_S = 0.30   # perception+inference cadence per student (~3 Hz)

# --------------------------------------------------------------------------
# Demo accounts (override with env var EMOLEARN_USERS='{"name": {"password": "...", "role": "student"}}')
# --------------------------------------------------------------------------
DEMO_USERS = {
    "teacher": {"password": "teach123", "role": "teacher"},
    "student1": {"password": "pass1", "role": "student"},
    "student2": {"password": "pass2", "role": "student"},
    "student3": {"password": "pass3", "role": "student"},
}
if os.environ.get("EMOLEARN_USERS"):
    DEMO_USERS = json.loads(os.environ["EMOLEARN_USERS"])


def authenticate(username: str, password: str, role: str) -> bool:
    rec = DEMO_USERS.get(username.strip())
    if not rec or rec["role"] != role:
        return False
    return hmac.compare_digest(
        hashlib.sha256(password.encode()).digest(),
        hashlib.sha256(rec["password"].encode()).digest())


# --------------------------------------------------------------------------
# Shared singletons (one per Streamlit server process)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Starting agent...")
def get_core() -> AgenticAI:
    return AgenticAI(AgentConfig(data_dir=DATA_DIR))


@st.cache_resource(show_spinner="Loading ML models (first run may train a synthetic fallback)...")
def get_engine() -> InferenceEngine:
    return InferenceEngine()


@st.cache_resource
def get_simulator() -> CohortSimulator:
    return CohortSimulator(get_core(), n_students=6)


def fmt_time(ts: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(ts))


# --------------------------------------------------------------------------
# Visual theme: palette, CSS, small HTML helpers
# --------------------------------------------------------------------------
STATE_COLORS = {"Engaged": "#16a34a", "Bored": "#d97706", "Confused": "#2563eb",
                "Frustrated": "#dc2626"}
PRIORITY_COLORS = {"high": "#dc2626", "medium": "#d97706", "low": "#ca8a04"}

CUSTOM_CSS = """
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1500px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.app-header {
    background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 100%);
    color: #f8fafc; padding: 1.1rem 1.4rem; border-radius: 12px; margin-bottom: 1.1rem;
}
.app-header .title {font-size: 1.55rem; font-weight: 700; line-height: 1.2;}
.app-header .sub {font-size: 0.9rem; opacity: 0.8; margin-top: 0.2rem;}
.badge {
    display: inline-block; padding: 0.15rem 0.65rem; border-radius: 999px;
    font-size: 0.78rem; font-weight: 600; color: #fff; letter-spacing: 0.02em;
}
.badge.outline {background: transparent !important; border: 1px solid currentColor;}
.section-label {
    font-size: 0.78rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.08em; color: #64748b; margin: 0.4rem 0 0.4rem 0;
}
div[data-testid="stMetric"] {
    background: rgba(100,116,139,0.08); border: 1px solid rgba(100,116,139,0.20);
    padding: 0.7rem 0.9rem; border-radius: 10px;
}
div[data-testid="stMetricLabel"] p {font-size: 0.8rem; opacity: 0.75;}
div[data-testid="stMetricValue"] {font-size: 1.6rem; font-weight: 700;}
div[data-testid="stSidebar"] {border-right: 1px solid rgba(100,116,139,0.2);}
button[role="tab"] {font-weight: 600;}
.alert-row {
    display: flex; gap: 0.7rem; align-items: baseline; padding: 0.45rem 0.2rem;
    border-bottom: 1px solid rgba(100,116,139,0.15);
}
.alert-row .ts {font-family: monospace; opacity: 0.65; font-size: 0.82rem;}
.alert-row .scope {font-weight: 600;}
.pacing {
    border-left: 5px solid #dc2626; background: rgba(220,38,38,0.08);
    padding: 0.7rem 1rem; border-radius: 6px; margin-bottom: 0.8rem;
}
</style>
"""


def inject_css():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def header(title: str, subtitle: str = ""):
    sub = f'<div class="sub">{subtitle}</div>' if subtitle else ""
    st.markdown(f'<div class="app-header"><div class="title">{title}</div>{sub}</div>',
                unsafe_allow_html=True)


def badge(text: str, color: str, outline: bool = False) -> str:
    cls = "badge outline" if outline else "badge"
    style = f"color:{color};" if outline else f"background:{color};"
    return f'<span class="{cls}" style="{style}">{text}</span>'


def state_badge(state: str) -> str:
    return badge(str(state), STATE_COLORS.get(state, "#64748b"))


def section(label: str):
    st.markdown(f'<div class="section-label">{label}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------
# WebRTC video processor (runs in a worker thread, one instance per student stream)
# --------------------------------------------------------------------------
if HAS_WEBRTC:
    class StudentProcessor(VideoProcessorBase):
        def __init__(self, student_id: str, core: AgenticAI, engine: InferenceEngine):
            self.student_id, self.core, self.engine = student_id, core, engine
            self._ivp: Optional[IVPProcessor] = None   # created lazily inside the worker thread
            self._last_t = 0.0
            self._event = None
            self._bbox = None
            self._score: Optional[float] = None
            self.paused = False
            self.error: Optional[str] = None

        def recv(self, frame):
            img = frame.to_ndarray(format="bgr24")
            if self.paused:
                return av.VideoFrame.from_ndarray(img, format="bgr24")
            try:
                if self._ivp is None:
                    self._ivp = IVPProcessor(max_num_faces=3, draw_overlay=False, process_width=480)
                disp = self._ivp.resize_for_processing(img)
                now = time.time()
                if now - self._last_t >= ANALYSIS_INTERVAL_S:
                    self._last_t = now
                    feats = self._ivp.process_frame(img)
                    ev = self._ivp.make_telemetry(self.student_id, feats, "webcam")
                    ev = self.engine.annotate(ev, feats.to_vector())
                    self.core.ingest(ev)
                    self._event, self._bbox = ev, feats.roi_face_bbox
                    snap = self.core.student_snapshot(self.student_id)
                    self._score = snap.get("score")
                if self._event is not None:
                    if self._bbox is not None:
                        x1, y1, x2, y2 = self._bbox
                        cv2.rectangle(disp, (x1, y1), (x2, y2), (60, 200, 60), 2)
                    draw_state_overlay(disp, self._event, self._score)
                self.core.push_frame(self.student_id, disp, time.time())
                return av.VideoFrame.from_ndarray(disp, format="bgr24")
            except Exception as exc:  # never kill the stream from the callback
                self.error = f"{type(exc).__name__}: {exc}"
                cv2.putText(img, "Perception error - see terminal", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                print(f"[main] perception error: {self.error}")
                return av.VideoFrame.from_ndarray(img, format="bgr24")


# --------------------------------------------------------------------------
# Login page
# --------------------------------------------------------------------------
def login_page():
    header("AI Emotion Detection - Online Learning & Proctoring",
           "Agentic AI for engagement support and exam integrity")
    _, mid, _ = st.columns([1, 1.4, 1])
    with mid:
        _login_form()


def _login_form():
    if st.session_state.get("flash_summary"):
        st.success("Your session has ended. Here is your summary:")
        st.markdown(st.session_state.pop("flash_summary"))

    section("Sign in")
    role_label = st.radio("Sign in as", ["Student", "Teacher / Proctor"], horizontal=True,
                          label_visibility="collapsed")
    role = "student" if role_label == "Student" else "teacher"
    with st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        consent = True
        if role == "student":
            consent = st.checkbox(
                "I consent to webcam analysis of my facial features for engagement support. "
                "In exam mode, flagged moments (snapshot + short clip) are saved for human review.")
        ok = st.form_submit_button("Sign in", type="primary", use_container_width=True)
    if ok:
        if not consent:
            st.error("Consent is required for students.")
        elif authenticate(username, password, role):
            st.session_state.update(user=username.strip(), role=role)
            st.rerun()
        else:
            st.error("Invalid credentials for this role.")
    with st.expander("Demo accounts"):
        st.code("\n".join(f"{u} / {v['password']}  ({v['role']})" for u, v in DEMO_USERS.items()))


# --------------------------------------------------------------------------
# STUDENT DASHBOARD
# --------------------------------------------------------------------------
@st.fragment(run_every=1.5)
def student_copilot_panel(student_id: str):
    core = get_core()
    snap = core.student_snapshot(student_id)
    if not snap.get("ready"):
        st.info("Waiting for video... press START on the video panel and allow camera access.")
        return

    score = snap["score"]
    flags = snap["flags"]
    c1, c2 = st.columns(2)
    c1.metric("Engagement score", f"{score:.0f} / 100" if score is not None else "-")
    c2.metric("Current state", snap["state"], help=f"Model confidence {snap['confidence'] * 100:.0f}%")
    st.progress(min(max((score or 0) / 100, 0.0), 1.0))
    if snap["mode"] == "exam":
        if flags:
            st.warning("Proctoring: " + ", ".join(flags).replace("_", " ").lower())
        else:
            st.caption("Exam mode: monitoring active - no issues detected.")
    if not snap["live"]:
        st.caption("No recent video - is the camera running?")

    scores = snap["scores"]
    if scores:
        section("Affect levels (0-3)")
        st.bar_chart(pd.DataFrame({"level": scores}), height=170, color="#2563eb")

    st.markdown("---")
    section("AI Copilot")
    seen = st.session_state.setdefault("seen_prompts", set())
    prompts = snap["prompts"][:5]
    if not prompts:
        st.caption("No suggestions right now - you're doing fine. I'll step in only if you seem stuck.")
    for p in prompts:
        if p["id"] not in seen:
            seen.add(p["id"])
            st.toast(p["message"][:120])
        with st.chat_message("assistant"):
            if p["kind"] == "summary":
                st.markdown(p["message"])
            else:
                tag = {"break_suggestion": "Break", "hint": "Hint", "engagement_boost": "Focus",
                       "proctor_notice": "Proctor"}.get(p["kind"], "Copilot")
                (st.warning if p["severity"] == "warning" else st.write)(f"**{tag}.** {p['message']}")
                st.caption(fmt_time(p["ts"]))
                cols = st.columns(max(len(p["options"]), 1))
                for col, opt in zip(cols, p["options"]):
                    if col.button(opt, key=f"{p['id']}-{opt}"):
                        core.ltm.log_intervention(time.time(), student_id, "student_ack", p["kind"], opt)
                        st.toast(f"Noted: {opt}")


@st.fragment(run_every=3)
def student_timeline_panel(student_id: str):
    snap = get_core().student_snapshot(student_id)
    section("My engagement timeline")
    tl = snap.get("timeline") if snap.get("ready") else None
    if not tl or len(tl) < 2:
        st.caption("The timeline appears after a few seconds of video.")
        return
    df = pd.DataFrame({"Engagement": [s if s is not None else np.nan for _, s, _ in tl]},
                      index=[datetime.fromtimestamp(t) for t, _, _ in tl])
    st.line_chart(df, height=220, color="#2563eb")
    counts = snap["state_counts"]
    total = sum(counts.values()) or 1
    chips = " ".join(f'{state_badge(k)} <span style="margin-right:0.6rem">{v * 100 / total:.0f}%</span>'
                     for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))
    st.markdown(f'<div class="section-label">Time in state</div>{chips}', unsafe_allow_html=True)


def student_page(student_id: str):
    core, engine = get_core(), get_engine()
    header(f"Student Dashboard", f"Signed in as {student_id}")
    if st.session_state.get("ended"):
        st.success("Session ended. Your summary:")
        st.markdown(st.session_state.get("summary", ""))
        if st.button("Back to login"):
            st.session_state.clear()
            st.rerun()
        return

    camera_modes = ["Live webcam (WebRTC)", "Snapshot mode"] if HAS_WEBRTC else ["Snapshot mode"]
    cam_mode = st.sidebar.radio("Camera mode", camera_modes)
    if not HAS_WEBRTC:
        st.sidebar.warning("streamlit-webrtc not installed: snapshot mode only.\n"
                           "`pip install streamlit-webrtc av`")
    st.sidebar.caption(f"ML mode: **{engine.mode}**")
    core.register_student(student_id, "webcam" if cam_mode.startswith("Live") else "snapshot")

    left, right = st.columns([3, 2])
    ctx = None
    with left:
        if cam_mode.startswith("Live"):
            ctx = webrtc_streamer(
                key=f"webrtc-{student_id}", mode=WebRtcMode.SENDRECV,
                rtc_configuration=RTCConfiguration(
                    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}),
                media_stream_constraints={"video": {"width": 640, "height": 480}, "audio": False},
                video_processor_factory=partial(StudentProcessor, student_id, core, engine),
                async_processing=True)
            if ctx.video_processor is not None and ctx.video_processor.error:
                st.error(f"Perception error: {ctx.video_processor.error}  "
                         "(is `mediapipe==0.10.14` installed?)")
        else:
            st.caption("Snapshot mode analyses one photo per click (use live mode for proctoring).")
            shot = st.camera_input("Take a snapshot")
            if shot is not None:
                data = shot.getvalue()
                digest = hashlib.md5(data).hexdigest()
                if st.session_state.get("last_snap") != digest:
                    st.session_state["last_snap"] = digest
                    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                    if "snap_ivp" not in st.session_state:
                        st.session_state["snap_ivp"] = IVPProcessor(
                            max_num_faces=3, draw_overlay=False, static_image_mode=True)
                    ivp = st.session_state["snap_ivp"]
                    feats = ivp.process_frame(frame)
                    ev = engine.annotate(ivp.make_telemetry(student_id, feats, "snapshot"),
                                         feats.to_vector())
                    core.ingest(ev)
                    disp = ivp.resize_for_processing(frame)
                    if feats.roi_face_bbox:
                        x1, y1, x2, y2 = feats.roi_face_bbox
                        cv2.rectangle(disp, (x1, y1), (x2, y2), (60, 200, 60), 2)
                    snap = core.student_snapshot(student_id)
                    draw_state_overlay(disp, ev, snap.get("score"))
                    st.image(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB), caption="Analysed frame")
        with st.container(border=True):
            student_timeline_panel(student_id)
    with right:
        with st.container(border=True):
            student_copilot_panel(student_id)

    # sidebar actions (after the video call so the stream can be paused)
    st.sidebar.divider()
    if st.sidebar.button("End session & get summary", type="primary"):
        if ctx is not None and ctx.video_processor is not None:
            ctx.video_processor.paused = True
        st.session_state["summary"] = core.end_student_session(student_id)
        st.session_state["ended"] = True
        st.rerun()


# --------------------------------------------------------------------------
# TEACHER / PROCTOR DASHBOARD
# --------------------------------------------------------------------------


@st.fragment(run_every=2)
def room_panel():
    core = get_core()
    snap = core.teacher_snapshot()
    roster, cohort = snap["roster"], snap["cohort"]
    online = [r for r in roster if r["status"] == "online"]
    open_incidents = sum(1 for i in core.ltm.recent_incidents(500) if i["status"] == "open")

    # toast newly raised high-priority alerts once
    last_seen = st.session_state.get("last_alert_ts", 0.0)
    for a in reversed(snap["alerts"]):
        if a["ts"] > last_seen and a["priority"] == "high":
            st.toast(a["message"])
    if snap["alerts"]:
        st.session_state["last_alert_ts"] = max(a["ts"] for a in snap["alerts"])

    if cohort.get("alert_active"):
        st.markdown(
            f'<div class="pacing"><b>PACING ALERT</b> &nbsp;{cohort["pct_confused"] * 100:.0f}% of '
            f'visible students look confused ({cohort["confused"]}/{cohort["visible"]}). '
            f'Consider pausing to re-explain.</div>', unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Students online", f"{len(online)} / {len(roster)}")
    avg = cohort.get("avg_score")
    k2.metric("Avg engagement", f"{avg:.0f}/100" if avg is not None else "-")
    k3.metric("Confused now", f"{cohort.get('pct_confused', 0) * 100:.0f}%")
    k4.metric("Open incidents", open_incidents)
    mode_color = "#dc2626" if snap["mode"] == "exam" else "#2563eb"
    mode_note = ("strict proctoring thresholds (>4 s absent, >5 s gaze-away, multiple faces)."
                 if snap["mode"] == "exam" else "relaxed thresholds (x3) for lecture context.")
    st.markdown(f'{badge(snap["mode"].upper() + " MODE", mode_color)} &nbsp;'
                f'<span style="opacity:0.75">{mode_note}</span>', unsafe_allow_html=True)
    st.write("")

    c1, c2 = st.columns([3, 2])
    with c1, st.container(border=True):
        section("Cohort confusion tracker")
        hist = snap["cohort_history"][-150:]
        if len(hist) >= 2:
            df = pd.DataFrame({"% confused": [h["pct_confused"] for h in hist],
                               "alert threshold (40%)": 40.0},
                              index=[datetime.fromtimestamp(h["ts"]) for h in hist])
            st.line_chart(df, height=230, color=["#2563eb", "#dc2626"])
        else:
            st.caption("Waiting for students... start the simulated classroom in the sidebar to demo.")
    with c2, st.container(border=True):
        section("Room sentiment")
        sc = cohort.get("state_counts") or {}
        if sc:
            sdf = pd.DataFrame({"state": list(sc), "students": list(sc.values())})
            sdf["colour"] = sdf["state"].map(lambda s: STATE_COLORS.get(s, "#64748b"))
            st.bar_chart(sdf, x="state", y="students", color="colour", height=230)
        else:
            st.caption("No visible students.")

    a_col, r_col = st.columns([2, 3])
    with a_col, st.container(border=True):
        section("Alerts")
        if not snap["alerts"]:
            st.caption("No alerts yet.")
        for a in snap["alerts"][:8]:
            pr = a["priority"]
            st.markdown(
                f'<div class="alert-row">{badge(pr.upper(), PRIORITY_COLORS.get(pr, "#64748b"))}'
                f'<span class="ts">{fmt_time(a["ts"])}</span>'
                f'<span><span class="scope">{a["scope"]}</span> - {a["message"]}</span></div>',
                unsafe_allow_html=True)

    with r_col, st.container(border=True):
        section("Roster")
        if roster:
            df = pd.DataFrame(roster).rename(columns={
                "student_id": "Student", "source": "Source", "status": "Status", "state": "State",
                "engagement": "Engagement", "face": "Face", "faces": "Faces", "flags": "Flags",
                "glances_ignored": "Glances ignored", "last_seen_s": "Last seen (s)"})
            st.dataframe(
                df, use_container_width=True, hide_index=True,
                column_config={
                    "Engagement": st.column_config.ProgressColumn(
                        "Engagement", min_value=0, max_value=100, format="%d"),
                    "Face": st.column_config.CheckboxColumn("Face"),
                })
        else:
            st.caption("No students connected.")


@st.fragment(run_every=4)
def incident_table_panel():
    rows = get_core().ltm.recent_incidents(200)
    if not rows:
        st.caption("No incidents recorded.")
        return
    st.dataframe(incidents_df(rows), use_container_width=True, hide_index=True)


def incidents_df(rows) -> pd.DataFrame:
    out = []
    for r in rows:
        d = json.loads(r["details"] or "{}")
        out.append({"ID": r["id"], "Time": fmt_time(r["ts"]), "Student": r["student_id"],
                    "Type": r["type"], "Severity": r["severity"],
                    "Duration (s)": d.get("duration_s"), "Context": r["mode"],
                    "Status": r["status"], "Snapshot": "Saved" if r["snapshot_path"] else "Pending",
                    "Clip": "Saved" if r["clip_path"] else "Recording"})
    return pd.DataFrame(out)


def incident_review():
    core = get_core()
    rows = core.ltm.recent_incidents(200)
    top = st.columns([1, 1, 4])
    if top[0].button("Refresh list"):
        st.rerun()
    if rows:
        top[1].download_button("Download CSV", incidents_df(rows).to_csv(index=False),
                               "incidents.csv", "text/csv")
    if not rows:
        return
    labels = {r["id"]: f"#{r['id']}  {fmt_time(r['ts'])}  {r['student_id']}  {r['type']} ({r['severity']})"
              for r in rows}
    chosen = st.selectbox("Review incident", list(labels), format_func=labels.get)
    inc = next(r for r in rows if r["id"] == chosen)
    c1, c2 = st.columns(2)
    with c1:
        section("Snapshot")
        if inc["snapshot_path"] and os.path.isfile(inc["snapshot_path"]):
            st.image(inc["snapshot_path"])
        else:
            st.caption("Snapshot not available.")
    with c2:
        section("Clip (5 s before / 5 s after)")
        if inc["clip_path"] and os.path.isfile(inc["clip_path"]):
            st.image(inc["clip_path"])
        else:
            st.caption("Clip still being recorded (post-event 5 s)... press Refresh.")
    st.json(json.loads(inc["details"] or "{}"), expanded=False)
    b1, b2, b3 = st.columns(3)
    for col, (label, status) in zip((b1, b2, b3), (("Mark reviewed", "reviewed"),
                                                   ("False positive", "false_positive"),
                                                   ("Escalate", "escalated"))):
        if col.button(label, key=f"st-{status}-{inc['id']}"):
            core.ltm.set_incident_status(inc["id"], status)
            st.rerun()
    st.caption("Flags are advisory signals - a human must review before any decision is made.")


def teacher_page(user: str):
    core, sim = get_core(), get_simulator()
    header("Teacher / Proctor Dashboard", f"Signed in as {user}")
    st.sidebar.subheader("Session controls")
    mode_label = st.sidebar.radio(
        "Session mode", ["Exam (strict proctoring)", "Lecture (relaxed)"],
        index=0 if core.mode == "exam" else 1)
    core.set_mode("exam" if mode_label.startswith("Exam") else "lecture")

    st.sidebar.subheader("Simulated classroom")
    st.sidebar.caption("6 virtual students so you can demo room-wide analytics with one webcam.")
    scenario = st.sidebar.selectbox("Scenario", CohortSimulator.SCENARIOS,
                                    index=CohortSimulator.SCENARIOS.index(sim.scenario))
    sim_on = st.sidebar.toggle("Run simulated classroom", value=sim.running)
    if sim_on and (not sim.running or sim.scenario != scenario):
        sim.start(scenario)
    elif not sim_on and sim.running:
        sim.stop()

    st.sidebar.divider()
    if st.sidebar.button("End lecture & send summaries", type="primary"):
        sim.stop()
        st.session_state["class_summaries"] = core.end_lecture()
        st.sidebar.success("Summaries sent.")
    with st.sidebar.expander("Danger zone"):
        if st.checkbox("I understand this deletes all stored data") and st.button("Reset demo data"):
            core.ltm.reset()
            core.teacher_alerts.clear()
            st.success("Cleared.")

    tab_room, tab_inc, tab_sum = st.tabs(["Live room", "Proctoring incidents", "Summaries"])
    with tab_room:
        room_panel()
    with tab_inc:
        st.caption("Table auto-refreshes; use the review panel below to inspect evidence.")
        incident_table_panel()
        st.divider()
        incident_review()
    with tab_sum:
        summaries = core.ltm.recent_summaries(30)
        if not summaries:
            st.caption("No summaries yet - they are generated when a session ends.")
        for s in summaries:
            title = "Class report" if s["student_id"] == "__class__" else f"Student {s['student_id']}"
            with st.expander(f"{title} - {fmt_time(s['ts'])}"):
                st.markdown(s["text"])


# --------------------------------------------------------------------------
# App entry
# --------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="AI Emotion Detection & Proctoring", layout="wide")
    inject_css()
    user, role = st.session_state.get("user"), st.session_state.get("role")
    if not user:
        login_page()
        return
    with st.sidebar:
        st.markdown(f"**{user}**<br><span style='opacity:0.7'>{role}</span>",
                    unsafe_allow_html=True)
        if st.button("Log out", use_container_width=True):
            if role == "student" and not st.session_state.get("ended"):
                summary = get_core().end_student_session(user)
            else:
                summary = st.session_state.get("summary", "")
            st.session_state.clear()
            if summary:
                st.session_state["flash_summary"] = summary
            st.rerun()
    if role == "student":
        student_page(user)
    else:
        teacher_page(user)


main()
