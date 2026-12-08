"""
agentic_ai.py
Module 3: Agentic AI layer

A lightweight, dependency-free autonomous agent (custom state-machine
loop -- no external agent framework required, so it runs anywhere).

Implements the four classic agentic components explicitly:
  - Perception        : ingest Module 2's per-frame prediction
  - Memory / Context   : rolling window of recent states (short-term),
                         plus running counters (long-term/session)
  - Reasoning/Planning : rule + threshold based policy that turns a
                         sequence of states into an escalation level
  - Action/Tool exec   : a registry of callable "tools" the agent can
                         invoke (nudge, suggest_break, alert_instructor,
                         adjust_content, log_event)

DAiSEE scale reminder: each of engagement/boredom/confusion/frustration
is an ordinal label in {0,1,2,3} (0 = very low, 3 = very high).
"""

import time
import json
from collections import deque, Counter
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Callable, Dict, List, Optional


class EscalationLevel(IntEnum):
    NONE = 0
    NUDGE = 1
    BREAK_SUGGESTION = 2
    CONTENT_ADJUST = 3
    INSTRUCTOR_ALERT = 4


@dataclass
class PerceptEvent:
    """One perceived timestep (output of Module 2 + Module 1 raw feats)."""
    timestamp: float
    engagement: int
    boredom: int
    confusion: int
    frustration: int
    face_present: bool = True


@dataclass
class AgentAction:
    name: str
    reason: str
    level: EscalationLevel
    payload: Dict = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self):
        return {
            "action": self.name,
            "level": int(self.level),
            "reason": self.reason,
            "payload": self.payload,
            "timestamp": self.timestamp,
        }


# ---------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------
class AgentMemory:
    """Short-term rolling window + long-term session counters."""

    def __init__(self, window_size: int = 60):
        self.window_size = window_size
        self.history: deque = deque(maxlen=window_size)
        self.action_log: List[AgentAction] = []
        self.session_start = time.time()
        self.no_face_streak = 0

    def add(self, event: PerceptEvent):
        self.history.append(event)
        self.no_face_streak = 0 if event.face_present else self.no_face_streak + 1

    def log_action(self, action: AgentAction):
        self.action_log.append(action)

    def mean_state(self) -> Dict[str, float]:
        if not self.history:
            return {"engagement": 1.5, "boredom": 1.5, "confusion": 0.0, "frustration": 0.0}
        n = len(self.history)
        return {
            "engagement": sum(e.engagement for e in self.history) / n,
            "boredom": sum(e.boredom for e in self.history) / n,
            "confusion": sum(e.confusion for e in self.history) / n,
            "frustration": sum(e.frustration for e in self.history) / n,
        }

    def consecutive_low_engagement(self, threshold: int = 1) -> int:
        streak = 0
        for e in reversed(self.history):
            if e.engagement <= threshold:
                streak += 1
            else:
                break
        return streak

    def recent_action_levels(self, seconds: float = 90.0) -> Counter:
        cutoff = time.time() - seconds
        return Counter(a.name for a in self.action_log if a.timestamp >= cutoff)


# ---------------------------------------------------------------------
# Action / Tool registry
# ---------------------------------------------------------------------
class ToolRegistry:
    """Executable 'tools' the agent can invoke. Each tool is a plain
    function; swap these for real integrations (LMS API, Slack, email,
    UI toast, etc.) without touching the reasoning engine."""

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.tools: Dict[str, Callable[..., None]] = {
            "nudge_learner": self.nudge_learner,
            "suggest_break": self.suggest_break,
            "adjust_content_difficulty": self.adjust_content_difficulty,
            "alert_instructor": self.alert_instructor,
            "log_event": self.log_event,
        }

    def execute(self, name: str, **kwargs):
        if name not in self.tools:
            raise ValueError(f"Unknown tool: {name}")
        return self.tools[name](**kwargs)

    def _emit(self, msg: str):
        if self.verbose:
            print(f"[agent-action] {msg}")

    def nudge_learner(self, reason: str = ""):
        self._emit(f"NUDGE -> 'Still with us? Try to refocus on the material.' ({reason})")

    def suggest_break(self, reason: str = ""):
        self._emit(f"BREAK SUGGESTION -> 'You seem fatigued, take a 5-minute break.' ({reason})")

    def adjust_content_difficulty(self, direction: str = "simplify", reason: str = ""):
        self._emit(f"CONTENT ADJUST ({direction}) -> {reason}")

    def alert_instructor(self, reason: str = ""):
        self._emit(f"INSTRUCTOR ALERT -> learner needs attention: {reason}")

    def log_event(self, payload: Optional[dict] = None):
        self._emit(f"LOG -> {json.dumps(payload or {})}")


# ---------------------------------------------------------------------
# Reasoning / Planning engine
# ---------------------------------------------------------------------
class ReasoningEngine:
    """Rule-based policy over the memory window. Deterministic and
    explainable (each decision carries a `reason` string), with simple
    cooldown logic to avoid spamming the learner with repeated nudges."""

    def __init__(self, cooldown_seconds: float = 20.0):
        self.cooldown_seconds = cooldown_seconds

    def decide(self, memory: AgentMemory) -> Optional[AgentAction]:
        if not memory.history:
            return None

        latest = memory.history[-1]
        avg = memory.mean_state()
        recent = memory.recent_action_levels(seconds=self.cooldown_seconds)

        # Priority 1: camera/attention totally lost for a while
        if memory.no_face_streak >= 15:
            return AgentAction(
                name="alert_instructor",
                reason=f"No face detected for {memory.no_face_streak} consecutive frames",
                level=EscalationLevel.INSTRUCTOR_ALERT,
            )

        # Priority 2: high frustration -> simplify content
        if avg["frustration"] >= 2.0 and "adjust_content_difficulty" not in recent:
            return AgentAction(
                name="adjust_content_difficulty",
                reason=f"Rolling frustration avg={avg['frustration']:.2f} >= 2.0",
                level=EscalationLevel.CONTENT_ADJUST,
                payload={"direction": "simplify"},
            )

        # Priority 3: high confusion -> also simplify / offer clarification
        if avg["confusion"] >= 2.0 and "adjust_content_difficulty" not in recent:
            return AgentAction(
                name="adjust_content_difficulty",
                reason=f"Rolling confusion avg={avg['confusion']:.2f} >= 2.0",
                level=EscalationLevel.CONTENT_ADJUST,
                payload={"direction": "add_explanation"},
            )

        # Priority 4: sustained low engagement / high boredom -> break
        low_streak = memory.consecutive_low_engagement(threshold=1)
        if low_streak >= 10 and "suggest_break" not in recent:
            return AgentAction(
                name="suggest_break",
                reason=f"Engagement <=1 for {low_streak} consecutive frames",
                level=EscalationLevel.BREAK_SUGGESTION,
            )

        # Priority 5: mild dip -> lightweight nudge
        if latest.engagement <= 1 and "nudge_learner" not in recent:
            return AgentAction(
                name="nudge_learner",
                reason=f"Instantaneous engagement={latest.engagement}",
                level=EscalationLevel.NUDGE,
            )

        return None


# ---------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------
class EngagementAgent:
    """Ties Perception -> Memory -> Reasoning -> Action into one loop."""

    def __init__(self, window_size: int = 60, cooldown_seconds: float = 20.0,
                 verbose: bool = True):
        self.memory = AgentMemory(window_size=window_size)
        self.reasoner = ReasoningEngine(cooldown_seconds=cooldown_seconds)
        self.tools = ToolRegistry(verbose=verbose)

    def perceive(self, prediction: Dict[str, int], face_present: bool = True) -> PerceptEvent:
        event = PerceptEvent(
            timestamp=time.time(),
            engagement=prediction.get("engagement", 0),
            boredom=prediction.get("boredom", 0),
            confusion=prediction.get("confusion", 0),
            frustration=prediction.get("frustration", 0),
            face_present=face_present,
        )
        self.memory.add(event)
        return event

    def step(self, prediction: Dict[str, int], face_present: bool = True) -> Optional[AgentAction]:
        """One full perceive -> reason -> act cycle. Returns the action
        taken this step, or None if the agent decided to do nothing."""
        self.perceive(prediction, face_present=face_present)
        action = self.reasoner.decide(self.memory)

        # Always log the raw state regardless of whether an intervention fired
        self.tools.execute("log_event", payload={
            "state": prediction, "face_present": face_present,
        })

        if action is not None:
            self.tools.execute(action.name, reason=action.reason,
                                **{k: v for k, v in action.payload.items()})
            self.memory.log_action(action)
        return action

    def summary(self) -> Dict:
        return {
            "session_duration_s": round(time.time() - self.memory.session_start, 1),
            "mean_state": self.memory.mean_state(),
            "total_actions": len(self.memory.action_log),
            "action_breakdown": dict(Counter(a.name for a in self.memory.action_log)),
        }


# ---------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------
if __name__ == "__main__":
    print("[agentic_ai] Self-test: simulating a disengaging learner...")
    agent = EngagementAgent(window_size=30, cooldown_seconds=1.0, verbose=True)

    # Simulate 20 steps of declining engagement, then recovery
    for step in range(20):
        eng = max(0, 3 - step // 4)
        pred = {"engagement": eng, "boredom": 3 - eng,
                "confusion": 1 if step % 7 == 0 else 0,
                "frustration": 1 if step > 12 else 0}
        agent.step(pred, face_present=True)
        time.sleep(0.05)

    print("\n[agentic_ai] Session summary:")
    print(json.dumps(agent.summary(), indent=2))
