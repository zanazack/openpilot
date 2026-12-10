"""The hazard detector on the comma four (D-24): frames out, verdicts in, alerts on openpilot's screen.

modeld side (``HazardClient``, used by ``intel_remote``):

* after each RESULT it offers the road-camera buffer to ``hazard_link.DetFrameSender`` (subsampled and sent by a background thread at the
  node's advertised rate, on the node's detector port; nothing on modeld's thread but a timestamp check);
* it decodes the RESULT tensor ``hazard`` (``hazard.decode``) and writes the state the screen needs to a small JSON file on tmpfs, on every
  change and every ``HEARTBEAT_S`` while RESULTs arrive.

selfdrived side (``HazardReader``, patch 0011 / 0011s): polls that file every cycle and returns which of its events to add:

* ``intelHazardCritical``: in path, time to collision under 2.5 s. "PEDESTRIAN AHEAD" / "ANIMAL AHEAD" / "OBSTACLE AHEAD", red, the stock
  FCW chime (``warningSoft``), ``Priority.HIGH``: below openpilot's FCW, stock AEB / FCW and every immediate-disable alert (``HIGHEST``).
* ``intelHazardWarning``: in path under 4.5 s or beside the path under 2.5 s. Same text, orange, no sound, ``Priority.MID``.
* ``intelHazardUnavailable``: the detector stopped working (or never started) while the node drives: "Hazard detector unavailable" for
  ``UNAVAILABLE_SHOW_S`` at ``Priority.LOWEST``, once per episode. The state is also on the node's /status.

Masking (decision D-33): a WARNING is dropped in any cycle in which a non-Intel alert of ``Priority.LOW`` or higher is raised. A CRITICAL
outranks only openpilot's minor prompts (``OUTRANKABLE``, e.g. "Turn exceeds steering limit") and never a safety-critical stock alert
(``protected``: collision warnings, disengagements, driver-monitoring escalation, steering faults). The 0.2 s alert duration bounds any
overlap with a protected alert that starts while a hazard alert is showing (``keep_alert`` is what patch 0011 calls). Nothing here
brakes: Profile A never commands gas or brake, and the stock Rivian AEB stays active and untouched.

Pure Python at import (selfdrived imports this); numpy only inside ``HazardClient``.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

STATE_PATH = "/dev/shm/intel_node_hazard.json"
HEARTBEAT_S = 0.2             # rewritten at least this often while RESULTs arrive, so STALE_S can be short
STALE_S = 0.6                 # a verdict older than this on the comma four (modeld stopped, node gone): nothing alerts
UNAVAILABLE_AFTER_S = 3.0     # not-ok this long while the node drives: show "unavailable"
UNAVAILABLE_SHOW_S = 6.0
STOCK_MASK_PRIORITY = 2       # events.Priority.LOW: a stock alert at or above it is never covered by a hazard WARNING
HIGH_PRIORITY = 4             # events.Priority.HIGH: never covered by a hazard CRITICAL either
DISABLE_TYPES = ("softDisable", "immediateDisable", "userDisable")
# D-33 (2026-12-04): the Priority.LOW / MID events of the pinned openpilot d95aef46 and sunnypilot 1d8788e9 (events.py, and sunnypilot's
# events_sp) that a CRITICAL hazard alert may cover: prompts and notices, none of them a collision warning, a disengagement, driver
# monitoring or a fault. tests/test_hazard.py re-reads both trees: every LOW / MID event must be in exactly one of these two sets.
OUTRANKABLE = frozenset({
    "steerSaturated", "laneChange", "laneChangeBlocked", "preLaneChangeLeft", "preLaneChangeRight", "brakeHold", "resumeRequired",
    "manualRestart", "startupCruiseCanceled",
    # sunnypilot
    "laneTurnLeft", "laneTurnRight", "speedLimitActive", "speedLimitChanged", "speedLimitPending", "speedLimitPreActive", "e2eChime",
    "laneChangeRoadEdge", "bigModelReady",
})
PROTECTED_LOW_MID = frozenset({
    "driverDistracted1", "driverDistracted2", "driverUnresponsive1", "driverUnresponsive2",   # driver-monitoring escalation
    "steerTempUnavailableSilent",                                                            # steering fault
    "ldw", "canError", "canBusMissing",                                                      # lane departure warning, CAN faults
    # sunnypilot: MADS hands the wheel / pedals back to the driver; the car is in the wrong gear
    "manualSteeringRequired", "manualLongitudinalRequired", "silentWrongGear",
})

CRITICAL, WARNING, UNAVAILABLE = "intelHazardCritical", "intelHazardWarning", "intelHazardUnavailable"
EVENT_NAMES = (CRITICAL, WARNING, UNAVAILABLE)
KIND_TEXT = {"pedestrian": "PEDESTRIAN AHEAD", "animal": "ANIMAL AHEAD", "large_animal": "LARGE ANIMAL AHEAD", "obstacle": "OBSTACLE AHEAD"}
STATUS_TEXT = {"off": "Detector off", "starting": "Detector starting", "stale": "No camera frames at the node",
               "unavailable": "Detector unavailable on the node"}
DEFAULT_SPEC = {
    CRITICAL: {"text1": "OBSTACLE AHEAD", "text2": "Be ready to brake", "status": "critical", "sound": "warningSoft", "priority": 4},
    WARNING: {"text1": "OBSTACLE AHEAD", "text2": "In your path", "status": "userPrompt", "sound": "none", "priority": 3},
    UNAVAILABLE: {"text1": "Hazard detector unavailable", "text2": "Drive with extra care", "status": "normal", "sound": "none", "priority": 0},
}
CURRENT: dict[str, dict] = {}


def alert_spec(name: str) -> dict:
    return CURRENT.get(name) or DEFAULT_SPEC[name]


def _distance_text(s: dict) -> str:
    r, ttc = s.get("range_m"), s.get("ttc_s")
    parts = []
    if isinstance(r, (int, float)) and r > 0:
        parts.append(f"~{r:.0f} m")
    if isinstance(ttc, (int, float)) and ttc >= 0:
        parts.append(f"{ttc:.1f} s")
    return " / ".join(parts)


def _is_intel(a) -> bool:
    return str(getattr(a, "alert_type", "")).startswith("intel")


def protected(a, critical: bool = False) -> bool:
    """Whether stock alert ``a`` (an openpilot Alert, ``alert_type`` "<event>/<event type>") must not be covered by a hazard alert.

    A hazard WARNING never covers any stock alert of Priority.LOW or higher. A hazard CRITICAL (decision D-33) covers only the minor
    prompts in OUTRANKABLE and the "engagement refused" notices (event type noEntry); it never covers Priority.HIGH or HIGHEST (openpilot's
    and the stock collision warnings, immediate disables, driver-monitoring level 3, speed limits of the system), any disable
    (softDisable, immediateDisable, userDisable), driver-monitoring escalation at any level, a steering fault, the lane departure
    warning, a CAN fault, or any event not listed (a new upstream event is protected until reviewed)."""
    pr = int(getattr(a, "priority", 0))
    if pr < STOCK_MASK_PRIORITY:
        return False
    if not critical or pr >= HIGH_PRIORITY:
        return True
    name, _, et = str(getattr(a, "alert_type", "")).partition("/")
    if et in DISABLE_TYPES:
        return True
    if et == "noEntry":
        return False
    return name not in OUTRANKABLE


def mask_ok(alerts, critical: bool = False) -> bool:
    """True when no non-Intel alert in this cycle's ``alerts`` is protected from a hazard alert of that level."""
    return not any(not _is_intel(a) and protected(a, critical) for a in alerts)


def keep_alert(alert, alerts) -> bool:
    """selfdrived (patch 0011): keep this hazard alert in this cycle's list? Critical and warning get their own boundary (D-33)."""
    name = str(getattr(alert, "alert_type", "")).partition("/")[0]
    return mask_ok(alerts, critical=name == CRITICAL)


class HazardWriter:
    """modeld side: the verdict as JSON on tmpfs. Never raises."""

    def __init__(self, path: str | Path | None = None, clock=time.monotonic):
        self.path = Path(path or os.getenv("INTEL_HAZARD_PATH", STATE_PATH))
        self.clock = clock
        self._written: str | None = None
        self._last = float("-inf")
        self.writes = 0

    def update(self, state: dict | None, attached: bool = True) -> None:
        s = dict(state or {"status": "off", "level": 0})
        s["attached"] = bool(attached)
        body = json.dumps(s, sort_keys=True)
        now = self.clock()
        if body == self._written and now - self._last < HEARTBEAT_S:
            return
        s["t"] = now
        tmp = self.path.with_name(self.path.name + f".{os.getpid()}.tmp")
        try:
            tmp.write_text(json.dumps(s), encoding="utf-8")
            os.replace(tmp, self.path)
            self._written, self._last = body, now
            self.writes += 1
        except OSError:
            pass


class HazardReader:
    """selfdrived side: which hazard events to add this cycle; ``CURRENT`` carries their text to events.py's callbacks."""

    def __init__(self, path: str | Path | None = None, clock=time.monotonic):
        self.path = Path(path or os.getenv("INTEL_HAZARD_PATH", STATE_PATH))
        self.clock = clock
        self.state: dict | None = None
        self._mtime: int | None = None
        self._bad_since: float | None = None
        self._shown_at: float | None = None

    def _poll(self) -> None:
        try:
            m = self.path.stat().st_mtime_ns
            if m != self._mtime:
                s = json.loads(self.path.read_text(encoding="utf-8"))
                self.state, self._mtime = (s if isinstance(s, dict) else None), m
        except (OSError, ValueError):
            self.state, self._mtime = None, None

    def update(self, now: float | None = None) -> list[str]:
        now = self.clock() if now is None else now
        self._poll()
        CURRENT.clear()
        s, out = self.state, []
        if not s:
            return out
        t = s.get("t")
        fresh = isinstance(t, (int, float)) and 0.0 <= now - t <= STALE_S
        level = int(s.get("level") or 0) if fresh and s.get("status") == "ok" else 0
        text1 = KIND_TEXT.get(s.get("kind"), KIND_TEXT["obstacle"])
        if level >= 3:
            CURRENT[CRITICAL] = {**DEFAULT_SPEC[CRITICAL], "text1": text1, "text2": " ".join(p for p in ("Be ready to brake", _distance_text(s)) if p)}
            out.append(CRITICAL)
        elif level == 2:
            CURRENT[WARNING] = {**DEFAULT_SPEC[WARNING], "text1": text1, "text2": _distance_text(s) or "In your path"}
            out.append(WARNING)
        # only while modeld drives on the node and keeps writing: a file that went quiet means the small model drives (patch 0009 says why)
        bad = bool(s.get("attached")) and fresh and s.get("status") != "ok"
        if not bad:
            self._bad_since, self._shown_at = None, None
        else:
            self._bad_since = now if self._bad_since is None else self._bad_since
            if now - self._bad_since >= UNAVAILABLE_AFTER_S:
                self._shown_at = now if self._shown_at is None else self._shown_at
                if now - self._shown_at < UNAVAILABLE_SHOW_S:
                    CURRENT[UNAVAILABLE] = {**DEFAULT_SPEC[UNAVAILABLE],
                                            "text2": STATUS_TEXT.get(s.get("status"), DEFAULT_SPEC[UNAVAILABLE]["text2"])}
                    out.append(UNAVAILABLE)
        return out


class HazardClient:
    """intel_remote's handle on the detector: ``attach`` with the node's HELLO, ``before_frame`` before modeld overwrites the camera
    buffers, ``after_result`` with each RESULT. On a fallback nothing is needed: the file stops being rewritten and the reader shows
    nothing from a quiet file. Every method swallows its own errors."""

    def __init__(self, host: str, writer: HazardWriter | None = None):
        self.host = host
        self.writer = writer or HazardWriter()
        self.sender = None
        self.contract: dict | None = None
        self.last: dict | None = None

    def attach(self, contract: dict) -> None:
        try:
            hz = contract.get("hazard") if isinstance(contract, dict) else None
            self.contract = hz if isinstance(hz, dict) and int(hz.get("version", 0)) >= 1 else None
            if self.contract and int(self.contract.get("port") or 0) > 0 and self.sender is None:
                from .hazard_link import DetFrameSender
                self.sender = DetFrameSender(self.host, int(self.contract["port"]), float(self.contract.get("hz") or 20.0),
                                             int(self.contract.get("width") or 640))
        except Exception:  # noqa: BLE001
            self.sender = None

    def before_frame(self) -> None:
        if self.sender is not None:
            self.sender.gen += 1

    def after_result(self, out: dict, buf=None, geom=None, tfm=None, frame_id: int = 0, focal: float = 0.0) -> None:
        try:
            if self.sender is not None and buf is not None and geom is not None:
                self.sender.offer(buf, geom, tfm, frame_id, 0, focal)
            if self.contract is None:
                return
            from .hazard import decode
            self.last = decode(out.get("hazard")) if "hazard" in out else None
            self.writer.update(self.last or {"status": "unavailable", "level": 0}, attached=True)
        except Exception:  # noqa: BLE001
            pass

    def detached(self) -> None:
        try:
            self.writer.update({"status": "off", "level": 0}, attached=False)
        except Exception:  # noqa: BLE001
            pass

    def summary(self) -> dict:
        return {"contract": self.contract, "last": self.last, **({"tx": self.sender.summary()} if self.sender else {})}
