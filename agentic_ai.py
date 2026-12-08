"""
agentic_ai.py
Module 3: Agentic AI Core, Memory & Tool Registry
=================================================

A dependency-light autonomous agent (custom Perception -> Memory -> Reasoning -> Action
loop; no external agent framework needed) that consumes TelemetryEvents from Modules 1+2
and acts through a registry of tools.

  Perception ........ ingest(TelemetryEvent)           (events are throttled to ~4 Hz/student)
  Short-term memory . ShortTermMemory: deque of the last 60 events per student; smooths
                      frame-level noise (majority-vote state, mean scores) and tracks
                      time-based streaks (face absent / gaze away / multiple faces)
  Long-term memory .. LongTermMemory: SQLite - sessions, metrics, state counts,
                      timestamped proctoring incidents, interventions, alerts, summaries
  Reasoning ......... ReasoningEngine with PRIORITY RULES + COOLDOWN TIMERS
                        P1 Proctoring monitor  (context-aware: exam vs lecture)
                        P2 Room-wide pacing    (teacher: >40% of visible states "Confused")
                        P3 Student copilot     (sustained confusion / boredom / frustration)
  Tools ............. ToolRegistry:
                        trigger_student_ui_prompt()   alert_teacher_dashboard()
                        log_exam_incident_clip()      send_post_lecture_summary()

All timing logic uses the *event timestamps*, so behaviour is identical at any frame rate
and can be replayed/tested with virtual time (see the self-test at the bottom).

Run the self-test:   python agentic_ai.py
"""

from __future__ import annotations

import json
import os
import random
import sqlite3
import threading
import time
import uuid
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from ivp_processor import (FLAG_FACE_ABSENT, FLAG_MULTIPLE_FACES, TelemetryEvent)
from ml_inference import FLAG_GAZE_AWAY, engagement_score

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None

SEVERITY_ORDER = ["low", "medium", "high"]


# ---------------------------------------------------------------------------
# Configuration (every threshold in one place)
# ---------------------------------------------------------------------------
@dataclass
class AgentConfig:
    data_dir: str = "data"
    stm_size: int = 60                  # short-term memory length (events)
    min_event_interval: float = 0.25    # drop events arriving faster than this (per student)

    # Student copilot
    copilot_window_s: float = 15.0
    copilot_min_events: int = 8
    confusion_frac: float = 0.60        # share of window in "Confused" -> hint
    boredom_frac: float = 0.60
    frustration_frac: float = 0.50
    copilot_cooldown_s: float = 60.0    # per prompt kind
    break_cooldown_s: float = 180.0
    copilot_global_gap_s: float = 20.0  # min gap between ANY two prompts
    persistent_prompts: int = 2         # this many confusion prompts in window -> notify teacher
    persistent_window_s: float = 300.0

    # Proctoring (exam mode thresholds; lecture mode multiplies them)
    absent_s: float = 4.0
    away_s: float = 5.0
    multi_face_s: float = 2.0
    glance_grace_s: float = 1.0         # brief interruptions do not reset a streak
    glance_min_s: float = 0.7           # shorter blips are not counted as glances
    lecture_multiplier: float = 3.0
    escalate_factor: float = 3.0        # streak > factor x threshold -> escalated incident
    incident_cooldown_s: float = 30.0

    # Room-wide pacing
    cohort_threshold: float = 0.40
    cohort_min_size: int = 3            # need at least this many visible students
    cohort_stale_s: float = 6.0
    cohort_eval_interval_s: float = 2.0
    cohort_alert_cooldown_s: float = 120.0

    metric_interval_s: float = 2.0      # LTM metric sampling per student

    # Incident clips
    clip_pre_s: float = 5.0
    clip_post_s: float = 5.0
    clip_fps: int = 5
    clip_width: int = 320


# ---------------------------------------------------------------------------
# Short-term memory
# ---------------------------------------------------------------------------
class ShortTermMemory:
    """Rolling deque (default 60 events) + time-based streak tracking with a grace period."""
    STREAKS = ("absent", "away", "multi")

    def __init__(self, size: int = 60, grace_s: float = 1.0):
        self.events: Deque[TelemetryEvent] = deque(maxlen=size)
        self.grace_s = grace_s
        self._s = {n: {"start": None, "last": None, "fired": 0} for n in self.STREAKS}

    @staticmethod
    def _conditions(ev: TelemetryEvent) -> Dict[str, bool]:
        return {
            "absent": not ev.face_present,
            "away": ev.face_present and FLAG_GAZE_AWAY in ev.anomaly_flags,
            "multi": ev.num_faces > 1,
        }

    def add(self, ev: TelemetryEvent) -> List[Tuple[str, float]]:
        """Store the event; return streaks that just ended as [(name, duration_s)]."""
        self.events.append(ev)
        ended = []
        for name, active in self._conditions(ev).items():
            s = self._s[name]
            if active:
                if s["start"] is None:
                    s["start"], s["fired"] = ev.timestamp, 0
                s["last"] = ev.timestamp
            elif s["start"] is not None and ev.timestamp - s["last"] > self.grace_s:
                ended.append((name, s["last"] - s["start"]))
                s["start"], s["fired"] = None, 0
        return ended

    # -- streaks --------------------------------------------------------------
    def duration(self, name: str) -> float:
        s = self._s[name]
        return 0.0 if s["start"] is None else float(s["last"] - s["start"])

    def fired_level(self, name: str) -> int:
        return self._s[name]["fired"]

    def mark_fired(self, name: str, level: int) -> None:
        self._s[name]["fired"] = level

    # -- smoothing ------------------------------------------------------------
    def recent(self, window_s: float) -> List[TelemetryEvent]:
        if not self.events:
            return []
        now = self.events[-1].timestamp
        return [e for e in self.events if now - e.timestamp <= window_s]

    def smoothed_scores(self, window_s: float = 6.0) -> Optional[Dict[str, float]]:
        evs = [e for e in self.recent(window_s) if e.face_present and e.state_scores]
        if not evs:
            return None
        keys = evs[-1].state_scores.keys()
        return {k: float(np.mean([e.state_scores.get(k, 0.0) for e in evs])) for k in keys}

    def smoothed_state(self, window_s: float = 4.0) -> str:
        """Majority vote over a short window - one noisy frame cannot flip the state."""
        if not self.events:
            return "Unknown"
        if not self.events[-1].face_present:
            return "No face"
        votes = Counter(e.dominant_emotion for e in self.recent(window_s) if e.face_present)
        return votes.most_common(1)[0][0] if votes else "Unknown"

    def fraction(self, label: str, window_s: float) -> Tuple[float, int]:
        evs = [e for e in self.recent(window_s) if e.face_present]
        if not evs:
            return 0.0, 0
        return sum(1 for e in evs if e.dominant_emotion == label) / len(evs), len(evs)

    def __len__(self) -> int:
        return len(self.events)


# ---------------------------------------------------------------------------
# Long-term memory (SQLite)
# ---------------------------------------------------------------------------
class LongTermMemory:
    """Persistent store: sessions, metrics, state counts, incidents, interventions, alerts,
    summaries. One shared connection guarded by a lock (safe for Streamlit/WebRTC threads)."""

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY, student_id TEXT, mode TEXT,
        started REAL, ended REAL);
    CREATE TABLE IF NOT EXISTS metrics(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT,
        student_id TEXT, ts REAL, engagement REAL, boredom REAL, confusion REAL,
        frustration REAL, score REAL, dominant TEXT, confidence REAL, face_present INTEGER,
        num_faces INTEGER);
    CREATE TABLE IF NOT EXISTS state_counts(session_id TEXT, student_id TEXT, state TEXT,
        count INTEGER, PRIMARY KEY(session_id, state));
    CREATE TABLE IF NOT EXISTS incidents(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL,
        student_id TEXT, session_id TEXT, type TEXT, severity TEXT, details TEXT,
        snapshot_path TEXT, clip_path TEXT, status TEXT DEFAULT 'open', mode TEXT);
    CREATE TABLE IF NOT EXISTS interventions(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL,
        student_id TEXT, tool TEXT, kind TEXT, message TEXT);
    CREATE TABLE IF NOT EXISTS alerts(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL,
        scope TEXT, priority TEXT, student_id TEXT, message TEXT, details TEXT);
    CREATE TABLE IF NOT EXISTS summaries(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL,
        student_id TEXT, session_id TEXT, text TEXT);
    """

    def __init__(self, db_path: str):
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self.db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock, self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(self.SCHEMA)

    def _exec(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock, self._conn:
            return self._conn.execute(sql, params)

    def _query(self, sql: str, params: tuple = ()) -> List[dict]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    # -- sessions -------------------------------------------------------------
    def start_session(self, student_id: str, mode: str, ts: float) -> str:
        sid = uuid.uuid4().hex[:10]
        self._exec("INSERT INTO sessions VALUES(?,?,?,?,NULL)", (sid, student_id, mode, ts))
        return sid

    def end_session(self, session_id: str, ts: float) -> None:
        self._exec("UPDATE sessions SET ended=? WHERE id=?", (ts, session_id))

    # -- metrics / counts -----------------------------------------------------
    def log_metric(self, session_id, student_id, ts, scores: Dict[str, float], score: float,
                   dominant: str, confidence: float, face_present: bool, num_faces: int) -> None:
        self._exec(
            "INSERT INTO metrics(session_id,student_id,ts,engagement,boredom,confusion,"
            "frustration,score,dominant,confidence,face_present,num_faces) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (session_id, student_id, ts, scores.get("engagement"), scores.get("boredom"),
             scores.get("confusion"), scores.get("frustration"), score, dominant,
             confidence, int(face_present), num_faces))

    def save_state_counts(self, session_id: str, student_id: str, counts: Dict[str, int]) -> None:
        with self._lock, self._conn:
            for state, n in counts.items():
                self._conn.execute("INSERT OR REPLACE INTO state_counts VALUES(?,?,?,?)",
                                   (session_id, student_id, state, int(n)))

    # -- incidents / interventions / alerts ------------------------------------
    def add_incident(self, ts, student_id, session_id, itype, severity, details: dict, mode) -> int:
        cur = self._exec(
            "INSERT INTO incidents(ts,student_id,session_id,type,severity,details,snapshot_path,"
            "clip_path,status,mode) VALUES(?,?,?,?,?,?,'','', 'open', ?)",
            (ts, student_id, session_id, itype, severity, json.dumps(details), mode))
        return int(cur.lastrowid)

    def update_incident_media(self, incident_id: int, snapshot_path: Optional[str] = None,
                              clip_path: Optional[str] = None) -> None:
        if snapshot_path is not None:
            self._exec("UPDATE incidents SET snapshot_path=? WHERE id=?", (snapshot_path, incident_id))
        if clip_path is not None:
            self._exec("UPDATE incidents SET clip_path=? WHERE id=?", (clip_path, incident_id))

    def set_incident_status(self, incident_id: int, status: str) -> None:
        self._exec("UPDATE incidents SET status=? WHERE id=?", (status, incident_id))

    def recent_incidents(self, limit: int = 200, student_id: Optional[str] = None) -> List[dict]:
        if student_id:
            return self._query("SELECT * FROM incidents WHERE student_id=? ORDER BY ts DESC LIMIT ?",
                               (student_id, limit))
        return self._query("SELECT * FROM incidents ORDER BY ts DESC LIMIT ?", (limit,))

    def log_intervention(self, ts, student_id, tool, kind, message) -> None:
        self._exec("INSERT INTO interventions(ts,student_id,tool,kind,message) VALUES(?,?,?,?,?)",
                   (ts, student_id, tool, kind, message))

    def log_alert(self, ts, scope, priority, student_id, message, details: dict) -> None:
        self._exec("INSERT INTO alerts(ts,scope,priority,student_id,message,details) VALUES(?,?,?,?,?,?)",
                   (ts, scope, priority, student_id, message, json.dumps(details)))

    def recent_alerts(self, limit: int = 50) -> List[dict]:
        return self._query("SELECT * FROM alerts ORDER BY ts DESC LIMIT ?", (limit,))

    def save_summary(self, ts, student_id, session_id, text) -> None:
        self._exec("INSERT INTO summaries(ts,student_id,session_id,text) VALUES(?,?,?,?)",
                   (ts, student_id, session_id, text))

    def recent_summaries(self, limit: int = 20) -> List[dict]:
        return self._query("SELECT * FROM summaries ORDER BY ts DESC LIMIT ?", (limit,))

    # -- analytics --------------------------------------------------------------
    def session_stats(self, session_id: str) -> dict:
        sess = (self._query("SELECT * FROM sessions WHERE id=?", (session_id,)) or [{}])[0]
        m = (self._query("SELECT COUNT(*) n, AVG(score) avg_score, MIN(ts) t0, MAX(ts) t1 "
                         "FROM metrics WHERE session_id=? AND face_present=1", (session_id,)) or [{}])[0]
        counts = {r["state"]: r["count"] for r in
                  self._query("SELECT state,count FROM state_counts WHERE session_id=?", (session_id,))}
        student = sess.get("student_id", "")
        incidents = self._query("SELECT type, COUNT(*) n FROM incidents WHERE session_id=? GROUP BY type",
                                (session_id,))
        interventions = self._query("SELECT kind, COUNT(*) n FROM interventions "
                                    "WHERE student_id=? AND ts>=? GROUP BY kind",
                                    (student, sess.get("started", 0)))
        peak = self._query("SELECT ts, confusion FROM metrics WHERE session_id=? "
                           "ORDER BY confusion DESC LIMIT 1", (session_id,))
        return {"session": sess, "metric_rows": m.get("n") or 0, "avg_score": m.get("avg_score"),
                "state_counts": counts, "incidents": {r["type"]: r["n"] for r in incidents},
                "interventions": {r["kind"]: r["n"] for r in interventions},
                "peak_confusion": peak[0] if peak else None}

    def reset(self) -> None:
        with self._lock, self._conn:
            for t in ("metrics", "state_counts", "incidents", "interventions", "alerts",
                      "summaries", "sessions"):
                self._conn.execute(f"DELETE FROM {t}")


# ---------------------------------------------------------------------------
# Incident clip recorder (rolling JPEG buffer -> snapshot + 10 s animated GIF)
# ---------------------------------------------------------------------------
def _synthetic_frames(student_id: str, incident_type: str, n: int, w: int = 320, h: int = 240):
    """Placeholder frames used when a source has no video (simulated students)."""
    frames = []
    for i in range(n):
        img = np.full((h, w, 3), (38, 38, 44), np.uint8)
        cx = int(50 + (w - 100) * (i / max(n - 1, 1)))
        cv2.circle(img, (cx, h // 2 + 20), 22, (170, 170, 175), -1)
        cv2.putText(img, "SIMULATED CLIP", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1)
        cv2.putText(img, f"{student_id} | {incident_type}", (10, 48), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1)
        cv2.putText(img, f"frame {i + 1}/{n}", (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (200, 200, 200), 1)
        frames.append(img)
    return frames


class ClipRecorder:
    """Keeps ~13 s of JPEG frames per student. On an incident it saves a snapshot immediately
    and, after `clip_post_s` more seconds, writes a ~10 s GIF (5 s before + 5 s after)."""

    def __init__(self, cfg: AgentConfig, ltm: LongTermMemory):
        self.cfg, self.ltm = cfg, ltm
        self.clip_dir = os.path.join(cfg.data_dir, "clips")
        self.snap_dir = os.path.join(cfg.data_dir, "snapshots")
        os.makedirs(self.clip_dir, exist_ok=True)
        os.makedirs(self.snap_dir, exist_ok=True)
        self._buf: Dict[str, Deque[Tuple[float, bytes]]] = {}
        self._last_push: Dict[str, float] = {}
        self._pending: List[dict] = []
        self._lock = threading.RLock()

    def push_frame(self, student_id: str, frame_bgr: np.ndarray, ts: Optional[float] = None) -> None:
        ts = time.time() if ts is None else ts
        with self._lock:
            if ts - self._last_push.get(student_id, -1e18) < 1.0 / self.cfg.clip_fps:
                return
            self._last_push[student_id] = ts
        h, w = frame_bgr.shape[:2]
        small = cv2.resize(frame_bgr, (self.cfg.clip_width, int(h * self.cfg.clip_width / w)))
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 65])
        if not ok:
            return
        with self._lock:
            maxlen = int((self.cfg.clip_pre_s + self.cfg.clip_post_s + 3) * self.cfg.clip_fps)
            self._buf.setdefault(student_id, deque(maxlen=maxlen)).append((ts, buf.tobytes()))

    def start_clip(self, student_id: str, incident_id: int, incident_type: str, ts: float) -> None:
        stamp = f"incident_{incident_id}_{student_id}_{int(ts)}"
        snap_path = os.path.join(self.snap_dir, stamp + ".jpg")
        with self._lock:
            dq = self._buf.get(student_id)
            latest = None
            if dq:
                latest = min(dq, key=lambda it: abs(it[0] - ts))[1]
        if latest is not None:
            frame = cv2.imdecode(np.frombuffer(latest, np.uint8), cv2.IMREAD_COLOR)
        else:
            frame = _synthetic_frames(student_id, incident_type, 1)[0]
        cv2.imwrite(snap_path, frame)
        self.ltm.update_incident_media(incident_id, snapshot_path=snap_path)
        with self._lock:
            self._pending.append({"sid": student_id, "id": incident_id, "type": incident_type,
                                  "t0": ts - self.cfg.clip_pre_s, "t1": ts + self.cfg.clip_post_s,
                                  "path": os.path.join(self.clip_dir, stamp + ".gif")})

    def finalize_due(self, now: float, student_id: Optional[str] = None) -> None:
        """Finish clips whose post-roll has elapsed (or all of a student's clips if forced)."""
        with self._lock:
            due = [p for p in self._pending if now >= p["t1"] or (student_id and p["sid"] == student_id)]
            self._pending = [p for p in self._pending if p not in due]
            jobs = []
            for p in due:
                dq = self._buf.get(p["sid"], [])
                jobs.append((p, [b for t, b in dq if p["t0"] <= t <= p["t1"]]))
        for p, jpegs in jobs:  # encoded off the caller's thread so video callbacks never stall
            threading.Thread(target=self._write_clip, args=(p, jpegs), daemon=True).start()

    def _write_clip(self, p: dict, jpegs: List[bytes]) -> None:
        try:
            if Image is None:
                return
            if len(jpegs) >= 3:
                frames = [cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) for b in jpegs]
            else:
                n = int((self.cfg.clip_pre_s + self.cfg.clip_post_s) * self.cfg.clip_fps)
                frames = _synthetic_frames(p["sid"], p["type"], n)
            pil = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).convert(
                "P", palette=Image.ADAPTIVE, colors=64) for f in frames]
            pil[0].save(p["path"], save_all=True, append_images=pil[1:], loop=0,
                        duration=int(1000 / self.cfg.clip_fps), optimize=True)
            self.ltm.update_incident_media(p["id"], clip_path=p["path"])
        except Exception as exc:  # never let media errors break monitoring
            print(f"[agentic_ai] clip write failed for incident {p['id']}: {exc}")


# ---------------------------------------------------------------------------
# Per-student state
# ---------------------------------------------------------------------------
@dataclass
class StudentState:
    student_id: str
    source: str
    session_id: str
    stm: ShortTermMemory
    last_event: Optional[TelemetryEvent] = None
    last_ingest_ts: float = -1e18
    last_metric_ts: float = -1e18
    state_counts: Counter = field(default_factory=Counter)
    timeline: Deque[Tuple[float, Optional[float], str]] = field(default_factory=lambda: deque(maxlen=300))
    prompts: Deque[dict] = field(default_factory=lambda: deque(maxlen=30))
    prompt_log: List[Tuple[float, str]] = field(default_factory=list)
    glances_ignored: int = 0
    incident_count: int = 0


@dataclass
class Decision:
    rule: str
    priority: int
    tool: str
    kwargs: Dict[str, Any]


# ---------------------------------------------------------------------------
# Reasoning engine (priority rules + cooldown timers)
# ---------------------------------------------------------------------------
class CooldownTimer:
    def __init__(self):
        self._last: Dict[Any, float] = {}

    def ready(self, key, seconds: float, now: float) -> bool:
        return now - self._last.get(key, -1e18) >= seconds

    def mark(self, key, now: float) -> None:
        self._last[key] = now


COPILOT_MESSAGES = {
    "confusion": ("hint", "This part looks tricky. Want a simpler explanation or a worked example? "
                          "You can also flag it for your teacher.",
                  ["Show simpler explanation", "Ask teacher", "I'm fine"]),
    "boredom": ("engagement_boost", "Quick refocus: summarise the last point in one sentence, "
                                    "or try the 2-minute practice question.",
                ["Practice question", "Skip"]),
    "frustration": ("break_suggestion", "You seem frustrated. Take a 2-minute breather, stretch, "
                                        "then come back - the problem will look different.",
                    ["Start 2-min break", "Keep going"]),
}


class ReasoningEngine:
    """Rule-based, explainable policy. Every decision carries the rule name that fired."""

    PRIORITY_PROCTOR, PRIORITY_COHORT, PRIORITY_COPILOT = 1, 2, 3

    def __init__(self, cfg: AgentConfig):
        self.cfg = cfg
        self.cd = CooldownTimer()

    # -- helpers --------------------------------------------------------------
    def multiplier(self, mode: str) -> float:
        return 1.0 if mode == "exam" else self.cfg.lecture_multiplier

    @staticmethod
    def _shift(sev: str, delta: int) -> str:
        i = max(0, min(len(SEVERITY_ORDER) - 1, SEVERITY_ORDER.index(sev) + delta))
        return SEVERITY_ORDER[i]

    # -- P1: context-aware proctoring -----------------------------------------
    def proctoring(self, st: StudentState, ev: TelemetryEvent, mode: str) -> List[Decision]:
        c, mult = self.cfg, self.multiplier(mode)
        rules = [("FACE_ABSENT", "absent", c.absent_s, "high"),
                 ("MULTIPLE_FACES", "multi", c.multi_face_s, "high"),
                 ("GAZE_AWAY", "away", c.away_s, "medium")]
        out: List[Decision] = []
        for itype, streak, base_thr, base_sev in rules:
            thr = base_thr * mult
            dur = st.stm.duration(streak)
            level = 2 if dur > thr * c.escalate_factor else (1 if dur > thr else 0)
            if level == 0 or level <= st.stm.fired_level(streak):
                continue  # below threshold (micro-glance) or already reported for this streak
            if level == 1 and not self.cd.ready((st.student_id, itype), c.incident_cooldown_s, ev.timestamp):
                continue
            sev = base_sev if mode == "exam" else self._shift(base_sev, -1)
            if level == 2:
                sev = self._shift(sev, +1)
            st.stm.mark_fired(streak, level)
            self.cd.mark((st.student_id, itype), ev.timestamp)
            details = {"duration_s": round(dur, 1), "threshold_s": round(thr, 1), "level": level,
                       "num_faces": ev.num_faces, "context": mode,
                       "state": ev.dominant_emotion, "glances_ignored": st.glances_ignored}
            out.append(Decision(f"proctor:{itype}:L{level}", self.PRIORITY_PROCTOR,
                                "log_exam_incident_clip",
                                {"student_id": st.student_id, "incident_type": itype,
                                 "severity": sev, "details": details, "ts": ev.timestamp}))
            if sev in ("medium", "high"):
                out.append(Decision(f"proctor-alert:{itype}", self.PRIORITY_PROCTOR,
                                    "alert_teacher_dashboard",
                                    {"message": f"{st.student_id}: {itype.replace('_', ' ').lower()} "
                                                f"for {dur:.0f}s ({mode} mode)",
                                     "priority": sev, "scope": "student",
                                     "student_id": st.student_id, "details": details, "ts": ev.timestamp}))
            if mode == "exam" and itype in ("FACE_ABSENT", "MULTIPLE_FACES"):
                msg = ("Proctor notice: your face is not visible - please return to the camera frame."
                       if itype == "FACE_ABSENT" else
                       "Proctor notice: more than one person is visible. Please ensure you are alone.")
                out.append(Decision(f"proctor-notice:{itype}", self.PRIORITY_PROCTOR,
                                    "trigger_student_ui_prompt",
                                    {"student_id": st.student_id, "kind": "proctor_notice",
                                     "message": msg, "severity": "warning", "ts": ev.timestamp}))
        return out

    # -- P2: room-wide pacing -------------------------------------------------
    def cohort(self, n_visible: int, n_confused: int, confused_ids: List[str],
               now: float) -> Optional[Decision]:
        c = self.cfg
        if n_visible < c.cohort_min_size or n_visible == 0:
            return None
        frac = n_confused / n_visible
        if frac > c.cohort_threshold and self.cd.ready("cohort_confusion", c.cohort_alert_cooldown_s, now):
            self.cd.mark("cohort_confusion", now)
            return Decision("pacing:cohort_confusion", self.PRIORITY_COHORT, "alert_teacher_dashboard", {
                "message": f"{frac * 100:.0f}% of visible students look confused "
                           f"({n_confused}/{n_visible}). Consider pausing to re-explain.",
                "priority": "high", "scope": "cohort", "student_id": None,
                "details": {"confused": n_confused, "visible": n_visible, "students": confused_ids[:10]},
                "ts": now})
        return None

    # -- P3: student copilot --------------------------------------------------
    def copilot(self, st: StudentState, ev: TelemetryEvent) -> List[Decision]:
        c, now = self.cfg, ev.timestamp
        if not ev.face_present:
            return []
        if not self.cd.ready((st.student_id, "any_prompt"), c.copilot_global_gap_s, now):
            return []
        candidates = (("frustration", "Frustrated", c.frustration_frac, c.break_cooldown_s),
                      ("confusion", "Confused", c.confusion_frac, c.copilot_cooldown_s),
                      ("boredom", "Bored", c.boredom_frac, c.copilot_cooldown_s))
        for key, label, frac_thr, cooldown in candidates:  # priority: frustration > confusion > boredom
            frac, n = st.stm.fraction(label, c.copilot_window_s)
            if n < c.copilot_min_events or frac < frac_thr:
                continue
            if not self.cd.ready((st.student_id, key), cooldown, now):
                continue
            kind, message, options = COPILOT_MESSAGES[key]
            self.cd.mark((st.student_id, key), now)
            self.cd.mark((st.student_id, "any_prompt"), now)
            out = [Decision(f"copilot:{key}", self.PRIORITY_COPILOT, "trigger_student_ui_prompt",
                            {"student_id": st.student_id, "kind": kind, "message": message,
                             "severity": "info", "options": options, "ts": now})]
            if key == "confusion":
                recent = [t for t, k in st.prompt_log if k == "hint" and now - t <= c.persistent_window_s]
                if len(recent) + 1 > c.persistent_prompts:  # persistent confusion -> involve the teacher
                    out.append(Decision("copilot:escalate_teacher", self.PRIORITY_COPILOT,
                                        "alert_teacher_dashboard",
                                        {"message": f"{st.student_id} has stayed confused despite "
                                                    f"{len(recent)} hints - may need 1:1 help.",
                                         "priority": "medium", "scope": "student",
                                         "student_id": st.student_id,
                                         "details": {"hints": len(recent)}, "ts": now}))
            return out
        return []


# ---------------------------------------------------------------------------
# Agent core (shared hub: memory + reasoning + tools + inboxes)
# ---------------------------------------------------------------------------
class AgenticAI:
    """
    One shared instance serves every student and the teacher dashboard (main.py caches it
    with st.cache_resource). Public API:
      ingest(event)                  -> list of executed actions
      push_frame(student_id, frame)  -> feed the incident clip buffer
      student_snapshot(student_id)   -> dict for the student dashboard
      teacher_snapshot()             -> dict for the teacher dashboard
      end_student_session(student_id), end_lecture(), set_mode("exam"|"lecture")
    """

    def __init__(self, config: Optional[AgentConfig] = None):
        self.cfg = config or AgentConfig()
        os.makedirs(self.cfg.data_dir, exist_ok=True)
        self.ltm = LongTermMemory(os.path.join(self.cfg.data_dir, "agent_memory.db"))
        self.recorder = ClipRecorder(self.cfg, self.ltm)
        self.reasoner = ReasoningEngine(self.cfg)
        self.tools = ToolRegistry(self)
        self.lock = threading.RLock()
        self.students: Dict[str, StudentState] = {}
        self.teacher_alerts: Deque[dict] = deque(maxlen=100)
        self.cohort_history: Deque[dict] = deque(maxlen=900)
        self.cohort_status: dict = {"visible": 0, "confused": 0, "pct_confused": 0.0,
                                    "state_counts": {}, "alert_active": False, "ts": 0.0}
        self.mode = "exam"
        self._last_cohort_eval = -1e18

    # -- mode -----------------------------------------------------------------
    def set_mode(self, mode: str) -> None:
        if mode not in ("exam", "lecture"):
            raise ValueError("mode must be 'exam' or 'lecture'")
        with self.lock:
            self.mode = mode

    # -- student lifecycle ------------------------------------------------------
    def _get_state(self, student_id: str, source: str, ts: float) -> StudentState:
        st = self.students.get(student_id)
        if st is None:
            st = StudentState(student_id, source,
                              self.ltm.start_session(student_id, self.mode, ts),
                              ShortTermMemory(self.cfg.stm_size, self.cfg.glance_grace_s))
            self.students[student_id] = st
        return st

    def register_student(self, student_id: str, source: str = "webcam") -> None:
        with self.lock:
            self._get_state(student_id, source, time.time())

    def _flush(self, st: StudentState) -> None:
        self.ltm.save_state_counts(st.session_id, st.student_id, dict(st.state_counts))

    def end_student_session(self, student_id: str, summarize: bool = True) -> str:
        """Close a student's session; returns the post-lecture summary text (if summarize)."""
        with self.lock:
            st = self.students.get(student_id)
            if st is None:
                return ""
            now = time.time()
            self.recorder.finalize_due(now, student_id=student_id)
            self._flush(st)
            self.ltm.end_session(st.session_id, now)
            text = ""
            if summarize:
                text = self.tools.send_post_lecture_summary(student_id=student_id)["text"]
            del self.students[student_id]
            return text

    def end_lecture(self) -> Dict[str, str]:
        """Teacher action: end every session, send each student a summary, build the class report."""
        with self.lock:
            summaries = {sid: self.end_student_session(sid, summarize=True)
                         for sid in list(self.students)}
            summaries["__class__"] = self.tools.send_post_lecture_summary(student_id=None)["text"]
            return summaries

    # -- perception entry point --------------------------------------------------
    def push_frame(self, student_id: str, frame_bgr: np.ndarray, ts: Optional[float] = None) -> None:
        self.recorder.push_frame(student_id, frame_bgr, ts)

    def ingest(self, event: TelemetryEvent) -> List[dict]:
        executed: List[dict] = []
        with self.lock:
            st = self._get_state(event.student_id, event.source, event.timestamp)
            if event.timestamp - st.last_ingest_ts < self.cfg.min_event_interval:
                return executed  # throttle: keep STM time-span independent of frame rate
            st.last_ingest_ts = event.timestamp

            ended = st.stm.add(event)
            for name, dur in ended:  # a short gaze-away that ended on its own = ignored glance
                if name == "away" and self.cfg.glance_min_s <= dur < self.cfg.away_s * self.reasoner.multiplier(self.mode):
                    st.glances_ignored += 1
            st.last_event = event
            st.state_counts[event.dominant_emotion if event.face_present else "No face"] += 1
            self._sample_metrics(st, event)
            self.recorder.finalize_due(event.timestamp)

            decisions = self.reasoner.proctoring(st, event, self.mode)
            if not decisions:  # P1 outranks P3: no coaching nudges while an incident is being handled
                decisions = self.reasoner.copilot(st, event)
            executed += self._execute(decisions)

            if event.timestamp - self._last_cohort_eval >= self.cfg.cohort_eval_interval_s:
                self._last_cohort_eval = event.timestamp
                executed += self._evaluate_cohort(event.timestamp)
        return executed

    def _execute(self, decisions: List[Decision]) -> List[dict]:
        done = []
        for d in sorted(decisions, key=lambda x: x.priority):
            result = self.tools.execute(d.tool, **d.kwargs)
            done.append({"rule": d.rule, "tool": d.tool, "result": result})
        return done

    def _sample_metrics(self, st: StudentState, ev: TelemetryEvent) -> None:
        if ev.timestamp - st.last_metric_ts < self.cfg.metric_interval_s:
            return
        st.last_metric_ts = ev.timestamp
        scores = st.stm.smoothed_scores()
        score = engagement_score(scores) if scores else None
        st.timeline.append((ev.timestamp, score, st.stm.smoothed_state()))
        self.ltm.log_metric(st.session_id, st.student_id, ev.timestamp, scores or {},
                            score if score is not None else 0.0, ev.dominant_emotion,
                            ev.confidence, ev.face_present, ev.num_faces)
        self._flush(st)

    def _evaluate_cohort(self, now: float) -> List[dict]:
        visible = {sid: st.stm.smoothed_state() for sid, st in self.students.items()
                   if st.last_event and st.last_event.face_present
                   and now - st.last_event.timestamp <= self.cfg.cohort_stale_s}
        n = len(visible)
        counts = Counter(visible.values())
        confused_ids = [s for s, v in visible.items() if v == "Confused"]
        pct = len(confused_ids) / n if n else 0.0
        scores = [engagement_score(s) for st in self.students.values()
                  if (s := st.stm.smoothed_scores()) and st.student_id in visible]
        self.cohort_status = {"visible": n, "confused": len(confused_ids), "pct_confused": pct,
                              "state_counts": dict(counts), "ts": now,
                              "avg_score": float(np.mean(scores)) if scores else None,
                              "alert_active": n >= self.cfg.cohort_min_size and pct > self.cfg.cohort_threshold}
        self.cohort_history.append({"ts": now, "visible": n, "pct_confused": pct * 100,
                                    "avg_score": self.cohort_status["avg_score"], **dict(counts)})
        d = self.reasoner.cohort(n, len(confused_ids), confused_ids, now)
        return self._execute([d]) if d else []

    # -- read APIs for the UI -------------------------------------------------
    def student_snapshot(self, student_id: str, now: Optional[float] = None) -> dict:
        now = time.time() if now is None else now
        with self.lock:
            st = self.students.get(student_id)
            if st is None or st.last_event is None:
                return {"ready": False}
            scores = st.stm.smoothed_scores()
            ev = st.last_event
            flags = list(ev.anomaly_flags)
            return {
                "ready": True, "live": now - ev.timestamp < 5.0,
                "score": engagement_score(scores) if scores else None,
                "state": st.stm.smoothed_state(), "confidence": ev.confidence,
                "scores": scores or {}, "flags": flags,
                "timeline": [(t, s, lab) for t, s, lab in st.timeline],
                "prompts": list(st.prompts), "stm_len": len(st.stm),
                "state_counts": dict(st.state_counts), "mode": self.mode,
            }

    def teacher_snapshot(self, now: Optional[float] = None) -> dict:
        now = time.time() if now is None else now
        with self.lock:
            roster = []
            for sid, st in self.students.items():
                ev = st.last_event
                if ev is None:
                    continue
                scores = st.stm.smoothed_scores()
                age = now - ev.timestamp
                roster.append({
                    "student_id": sid, "source": st.source,
                    "status": "online" if age < self.cfg.cohort_stale_s else "offline",
                    "state": st.stm.smoothed_state(),
                    "engagement": round(engagement_score(scores), 0) if scores else None,
                    "face": ev.face_present, "faces": ev.num_faces,
                    "flags": ", ".join(ev.anomaly_flags), "glances_ignored": st.glances_ignored,
                    "last_seen_s": round(age, 1)})
            return {"mode": self.mode, "roster": roster, "cohort": dict(self.cohort_status),
                    "cohort_history": list(self.cohort_history),
                    "alerts": list(self.teacher_alerts)}


# ---------------------------------------------------------------------------
# Tool registry: autonomous actions the agent can take
# ---------------------------------------------------------------------------
class ToolRegistry:
    """
    The four autonomous tools. Each is a plain method (swap the bodies for real LMS /
    e-mail / push integrations without touching the reasoning engine) and is also reachable
    through `execute(name, **kwargs)` / the `registry` dict.
    """

    def __init__(self, core: AgenticAI):
        self.core = core
        self._prompt_seq = 0
        self.registry: Dict[str, Callable[..., dict]] = {
            "trigger_student_ui_prompt": self.trigger_student_ui_prompt,
            "alert_teacher_dashboard": self.alert_teacher_dashboard,
            "log_exam_incident_clip": self.log_exam_incident_clip,
            "send_post_lecture_summary": self.send_post_lecture_summary,
        }

    def execute(self, name: str, **kwargs) -> dict:
        if name not in self.registry:
            raise ValueError(f"Unknown tool: {name}")
        return self.registry[name](**kwargs)

    def trigger_student_ui_prompt(self, student_id: str, kind: str, message: str,
                                  severity: str = "info", options: Optional[List[str]] = None,
                                  ts: Optional[float] = None) -> dict:
        """Show a Copilot nudge / break suggestion / proctor notice on the student's dashboard."""
        ts = time.time() if ts is None else ts
        st = self.core.students.get(student_id)
        self._prompt_seq += 1
        prompt = {"id": f"{int(ts * 1000)}-{self._prompt_seq}", "ts": ts, "kind": kind,
                  "message": message, "severity": severity, "options": options or []}
        if st is not None:
            st.prompts.appendleft(prompt)
            st.prompt_log.append((ts, kind))
        self.core.ltm.log_intervention(ts, student_id, "trigger_student_ui_prompt", kind, message)
        return prompt

    def alert_teacher_dashboard(self, message: str, priority: str = "medium", scope: str = "student",
                                student_id: Optional[str] = None, details: Optional[dict] = None,
                                ts: Optional[float] = None) -> dict:
        """Push an alert (cohort-wide pacing or per-student) to the teacher/proctor dashboard."""
        ts = time.time() if ts is None else ts
        alert = {"ts": ts, "priority": priority, "scope": scope, "student_id": student_id,
                 "message": message, "details": details or {}}
        self.core.teacher_alerts.appendleft(alert)
        self.core.ltm.log_alert(ts, scope, priority, student_id, message, details or {})
        return alert

    def log_exam_incident_clip(self, student_id: str, incident_type: str, severity: str = "medium",
                               details: Optional[dict] = None, ts: Optional[float] = None) -> dict:
        """Write a timestamped incident to LTM and capture a snapshot + ~10 s clip (5 s pre/post)."""
        ts = time.time() if ts is None else ts
        st = self.core.students.get(student_id)
        session_id = st.session_id if st else ""
        incident_id = self.core.ltm.add_incident(ts, student_id, session_id, incident_type,
                                                 severity, details or {}, self.core.mode)
        if st:
            st.incident_count += 1
        self.core.recorder.start_clip(student_id, incident_id, incident_type, ts)
        return {"incident_id": incident_id, "type": incident_type, "severity": severity}

    def send_post_lecture_summary(self, student_id: Optional[str] = None) -> dict:
        """Build + deliver the post-lecture report. With a student_id: that student's personal
        summary (shown in their dashboard, saved to data/summaries). Without: the class report
        for the teacher."""
        core, ts = self.core, time.time()
        out_dir = os.path.join(core.cfg.data_dir, "summaries")
        os.makedirs(out_dir, exist_ok=True)
        if student_id is not None:
            st = core.students.get(student_id)
            session_id = st.session_id if st else ""
            if st:
                core._flush(st)
            text = _format_student_summary(student_id, core.ltm.session_stats(session_id)) if session_id else ""
            core.ltm.save_summary(ts, student_id, session_id, text)
            if st:
                st.prompts.appendleft({"id": f"summary-{int(ts * 1000)}", "ts": ts, "kind": "summary",
                                       "message": text, "severity": "info", "options": []})
            target = student_id
        else:
            text = _format_class_summary(core)
            core.ltm.save_summary(ts, "__class__", "", text)
            target = "class"
        with open(os.path.join(out_dir, f"{target}_{int(ts)}.md"), "w", encoding="utf-8") as fh:
            fh.write(text)
        return {"student_id": student_id, "text": text}


# ---------------------------------------------------------------------------
# Summary formatting
# ---------------------------------------------------------------------------
def _format_student_summary(student_id: str, stats: dict) -> str:
    counts = stats["state_counts"]
    total = sum(counts.values()) or 1
    mix = ", ".join(f"{k} {v * 100 / total:.0f}%" for k, v in
                    sorted(counts.items(), key=lambda kv: -kv[1])) or "n/a"
    sess = stats["session"]
    minutes = ((sess.get("ended") or time.time()) - sess.get("started", time.time())) / 60.0
    avg = stats["avg_score"]
    lines = [f"**Post-lecture summary - {student_id}**",
             f"- Session length: {minutes:.1f} min  |  Mode: {sess.get('mode', '-')}",
             f"- Average engagement score: {avg:.0f}/100" if avg is not None else
             "- Average engagement score: n/a (no face data)",
             f"- Time in each state: {mix}",
             f"- Copilot nudges received: {sum(stats['interventions'].values())}"
             + (f" ({', '.join(f'{k} x{v}' for k, v in stats['interventions'].items())})"
                if stats["interventions"] else ""),
             f"- Proctoring incidents: {sum(stats['incidents'].values())}"
             + (f" ({', '.join(f'{k} x{v}' for k, v in stats['incidents'].items())})"
                if stats["incidents"] else "")]
    if counts.get("Confused", 0) / total > 0.25:
        lines.append("- Suggestion: confusion was frequent - revisit the topics you flagged and ask for help.")
    elif counts.get("Bored", 0) / total > 0.25:
        lines.append("- Suggestion: attention dipped often - try shorter study blocks with breaks.")
    else:
        lines.append("- Suggestion: nice focus - keep the same routine.")
    return "\n".join(lines)


def _format_class_summary(core: AgenticAI) -> str:
    ltm = core.ltm
    rows = ltm._query("SELECT student_id, AVG(score) s, COUNT(*) n FROM metrics "
                      "WHERE face_present=1 GROUP BY student_id ORDER BY s ASC")
    inc = ltm._query("SELECT type, COUNT(*) n FROM incidents GROUP BY type")
    alerts = ltm._query("SELECT priority, COUNT(*) n FROM alerts GROUP BY priority")
    peak = ltm._query("SELECT ts FROM alerts WHERE scope='cohort' ORDER BY ts DESC LIMIT 1")
    cls_avg = float(np.mean([r["s"] for r in rows])) if rows else None
    lines = ["**Class report**",
             f"- Students tracked: {len(rows)}"
             + (f"  |  Class average engagement: {cls_avg:.0f}/100" if cls_avg is not None else ""),
             f"- Teacher alerts: {sum(a['n'] for a in alerts)} "
             f"({', '.join(f'{a['priority']} x{a['n']}' for a in alerts) or 'none'})",
             f"- Proctoring incidents: {sum(i['n'] for i in inc)} "
             f"({', '.join(f'{i['type']} x{i['n']}' for i in inc) or 'none'})"]
    if peak:
        lines.append("- Last cohort-confusion alert at "
                     + time.strftime("%H:%M:%S", time.localtime(peak[0]["ts"])))
    if rows:
        lines.append("- Lowest average engagement: "
                     + ", ".join(f"{r['student_id']} ({r['s']:.0f})" for r in rows[:3]))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Simulated classroom (so the teacher dashboard can be demoed with one webcam)
# ---------------------------------------------------------------------------
_SIM_SCORES = {
    "Engaged": {"engagement": 2.6, "boredom": 0.4, "confusion": 0.4, "frustration": 0.3},
    "Bored": {"engagement": 0.9, "boredom": 2.4, "confusion": 0.5, "frustration": 0.4},
    "Confused": {"engagement": 1.8, "boredom": 0.7, "confusion": 2.4, "frustration": 1.0},
    "Frustrated": {"engagement": 1.2, "boredom": 1.0, "confusion": 1.5, "frustration": 2.5},
    "Neutral": {"engagement": 1.6, "boredom": 1.0, "confusion": 0.8, "frustration": 0.6},
}


class CohortSimulator:
    """Background thread that feeds synthetic students into the agent (no ML, no video).
    Scenarios: 'calm', 'confusion_wave' (triggers the >40% pacing alert), 'exam_violations'
    (absence / gaze-away / multiple faces / a micro-glance that must be ignored)."""

    SCENARIOS = ("calm", "confusion_wave", "exam_violations")

    def __init__(self, core: AgenticAI, n_students: int = 6, hz: float = 3.0):
        self.core, self.n, self.period = core, n_students, 1.0 / hz
        self.ids = [f"sim_{i + 1:02d}" for i in range(n_students)]
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self.scenario = "calm"
        self.running = False

    def start(self, scenario: str = "calm") -> None:
        self.stop()
        self.scenario = scenario
        self._stop.clear()
        self.running = True
        self._thread = threading.Thread(target=self._loop, args=(scenario, time.time()), daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        self.running = False
        for sid in self.ids:
            self.core.end_student_session(sid, summarize=False)

    def _plan(self, scenario: str, idx: int, t: float, rng: random.Random):
        """Return (emotion, face_present, num_faces, gaze_away) for sim student idx at time t."""
        emotion, face, faces, away = "Engaged", True, 1, False
        roll = rng.random()
        if roll < 0.12:
            emotion = "Neutral"
        if scenario == "calm" and roll > 0.97:
            emotion = "Confused"  # single-frame noise: smoothing should hide this
        if scenario == "confusion_wave" and 10 <= t < 70 and idx < max(3, int(self.n * 0.65)):
            emotion = "Confused" if rng.random() < 0.9 else "Engaged"
        if scenario == "exam_violations":
            c = t % 60
            if idx == 0 and 8 <= c < 17: away = True            # 9 s away -> incident
            if idx == 1 and 20 <= c < 28: face = False          # 8 s absent -> incident
            if idx == 2 and 32 <= c < 37: faces = 2             # 5 s multiple faces -> incident
            if idx == 3 and 12 <= c < 14: away = True           # 2 s glance -> ignored
        return emotion, face, faces, away

    def _loop(self, scenario: str, t0: float) -> None:
        rng = random.Random(7)
        while not self._stop.is_set():
            now = time.time()
            for idx, sid in enumerate(self.ids):
                emotion, face, faces, away = self._plan(scenario, idx, now - t0, rng)
                scores = {k: v + rng.uniform(-0.2, 0.2) for k, v in _SIM_SCORES[emotion].items()}
                flags = ([FLAG_FACE_ABSENT] if not face else []) + \
                        ([FLAG_MULTIPLE_FACES] if faces > 1 else []) + \
                        ([FLAG_GAZE_AWAY] if away and face else [])
                self.core.ingest(TelemetryEvent(
                    student_id=sid, timestamp=now, face_present=face, num_faces=faces if face else 0,
                    dominant_emotion=emotion if face else "Unknown",
                    confidence=round(rng.uniform(0.65, 0.95), 3) if face else 0.0,
                    anomaly_flags=flags, state_scores=scores if face else {},
                    states={k: int(round(v)) for k, v in scores.items()} if face else {},
                    source="simulated"))
            self._stop.wait(self.period)


# ---------------------------------------------------------------------------
# Self-test (virtual time - runs in about a second, no camera needed)
# ---------------------------------------------------------------------------
def _mk_event(sid, t, emotion="Engaged", face=True, faces=1, away=False):
    sc = _SIM_SCORES.get(emotion, _SIM_SCORES["Neutral"])
    flags = ([FLAG_FACE_ABSENT] if not face else []) + ([FLAG_MULTIPLE_FACES] if faces > 1 else []) + \
            ([FLAG_GAZE_AWAY] if away and face else [])
    return TelemetryEvent(sid, t, face, faces if face else 0, emotion if face else "Unknown", 0.9,
                          flags, {k: int(round(v)) for k, v in sc.items()} if face else {},
                          dict(sc) if face else {}, {}, "simulated")


if __name__ == "__main__":
    import shutil
    import tempfile

    tmp = tempfile.mkdtemp(prefix="agent_selftest_")
    core = AgenticAI(AgentConfig(data_dir=tmp))
    core.set_mode("exam")
    t0, failures = 1_000_000.0, []

    def check(name, cond):
        print(("PASS  " if cond else "FAIL  ") + name)
        if not cond:
            failures.append(name)

    def run(sid, start, end, **kw):
        t, acts = start, []
        while t <= end:
            acts += core.ingest(_mk_event(sid, t, **kw))
            t += 0.3
        return acts

    def incidents(sid, typ=None):
        return [i for i in core.ltm.recent_incidents(student_id=sid) if typ in (None, i["type"])]

    # Proctoring: micro-glance ignored, 6 s gaze-away flagged, absence >4 s flagged, multi-face flagged
    run("a", t0, t0 + 10)
    run("a", t0 + 10, t0 + 12, away=True)          # 2 s glance
    run("a", t0 + 12.3, t0 + 20)
    check("micro-glance (2s) ignored", not incidents("a", "GAZE_AWAY"))
    check("glance counted as ignored", core.students["a"].glances_ignored == 1)
    run("a", t0 + 20, t0 + 27, away=True)           # 7 s
    check("gaze-away >5s logs incident", len(incidents("a", "GAZE_AWAY")) == 1)
    run("b", t0, t0 + 3)
    run("b", t0 + 3, t0 + 6.5, face=False)          # 3.5 s absent
    check("absence <4s ignored", not incidents("b", "FACE_ABSENT"))
    run("b", t0 + 6.8, t0 + 12, face=False)         # now >4 s
    check("absence >4s logs incident", len(incidents("b", "FACE_ABSENT")) == 1)
    run("c", t0, t0 + 4, faces=2)
    check("multiple faces logs incident", len(incidents("c", "MULTIPLE_FACES")) == 1)
    check("teacher alerts raised", any(a["scope"] == "student" for a in core.teacher_alerts))

    # Lecture mode relaxes thresholds (x3)
    core.set_mode("lecture")
    run("d", t0, t0 + 3)
    run("d", t0 + 3, t0 + 10, face=False)           # 7 s absent < 12 s
    check("lecture mode: 7s absence not an incident", not incidents("d", "FACE_ABSENT"))
    core.set_mode("exam")

    # Copilot: sustained confusion -> prompt; cooldown prevents spam
    run("e", t0, t0 + 25, emotion="Confused")
    kinds = [k for _, k in core.students["e"].prompt_log]
    check("sustained confusion triggers a hint", kinds.count("hint") >= 1)
    n1 = kinds.count("hint")
    run("e", t0 + 25, t0 + 40, emotion="Confused")
    check("cooldown limits repeat hints", [k for _, k in core.students["e"].prompt_log].count("hint") <= n1 + 1)

    # Single noisy frame does not trigger anything
    run("f", t0, t0 + 20)
    core.ingest(_mk_event("f", t0 + 20.3, emotion="Confused"))
    check("one noisy frame -> no prompt", not core.students["f"].prompt_log)

    # Cohort: >40% confused -> high-priority teacher alert
    t = t0 + 100
    while t <= t0 + 120:  # interleaved in time, like a real classroom
        for sid in ("g1", "g2", "g3", "g4", "g5"):
            core.ingest(_mk_event(sid, t, emotion="Confused" if sid in ("g1", "g2", "g3") else "Engaged"))
        t += 0.3
    cohort_alerts = [a for a in core.teacher_alerts if a["scope"] == "cohort"]
    check("cohort >40% confused -> alert", len(cohort_alerts) >= 1 and cohort_alerts[0]["priority"] == "high")

    # LTM + summaries + clips
    time.sleep(1.5)  # allow clip writer threads (placeholder GIFs) to finish
    check("metrics persisted in SQLite", core.ltm._query("SELECT COUNT(*) n FROM metrics")[0]["n"] > 10)
    check("incident snapshot written", all(os.path.isfile(i["snapshot_path"]) for i in incidents("a")))
    core.recorder.finalize_due(t0 + 1e6)
    time.sleep(1.5)
    clips = [i["clip_path"] for i in core.ltm.recent_incidents() if i["clip_path"]]
    check("incident GIF clips written", len(clips) >= 1 and all(os.path.isfile(c) for c in clips))
    summ = core.end_student_session("e")
    check("post-lecture summary generated", "Post-lecture summary" in summ)
    check("class summary generated", "Class report" in core.end_lecture()["__class__"])

    shutil.rmtree(tmp, ignore_errors=True)
    print("\nALL TESTS PASSED" if not failures else f"\nFAILED: {failures}")
    raise SystemExit(1 if failures else 0)
