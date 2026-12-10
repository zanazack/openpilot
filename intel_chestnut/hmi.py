"""What the Intel node tells the driver, on the comma four's own screen (openpilot_overlay patch 0009 / 0009s).

Three things, each through openpilot's stock alert mechanism (selfdrived events -> AlertManager -> selfdriveState -> UI):

* ``intelNodeFallback`` / ``intelNodeRestored``: why the comma four left the node for its on-device model, and when it is back.
  Informational, never a disengagement. On by default.
* ``intelDriverAlert``: the node driver channel's UN R171 Hands-On Request / Eyes-On Request / Direct Control Alert with its
  escalation (``driverchannel.AlertEscalator``, ST-01). Off by default until it is tried on the comma four.
* ``intelInterventionPrompt``: the DV-03 category prompt, one per disengagement, only at standstill and never while any other alert
  shows; the answer goes back to the node as the sensor-channel datagram ``learning.InterventionLog`` consumes. Off by default.

Every one of them sits at ``Priority.LOWER`` or ``LOWEST`` in events.py, below every stock driver-monitoring, steering-saturation and
collision alert, so the AlertManager always shows openpilot's own alert instead.

Data path: the node puts ``driver_hmi`` (``encode``) on a RESULT only while it has an alert or a prompt; modeld's ``intel_remote``
writes ``HmiWriter`` state to a small JSON file on tmpfs (on change, and once a second as a heartbeat); selfdrived's ``HmiReader``
polls it at 10 Hz and returns the event names to add. Pure Python, no numpy: it is imported by selfdrived.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

STATE_PATH = "/dev/shm/intel_node_hmi.json"
ANSWER_PATH = "/dev/shm/intel_node_hmi_answer.json"
FLAGS_FILE = Path(__file__).with_name("hmi_flags.json")      # written by scripts/install_overlay.sh --with-hmi-r171 / --with-hmi-prompt
DEFAULT_FLAGS = {"fallback": True, "r171": False, "prompt": False}
FLAG_ENV = {"fallback": "INTEL_HMI_FALLBACK", "r171": "INTEL_HMI_R171", "prompt": "INTEL_HMI_PROMPT"}

FALLBACK_SHOW_S = 8.0       # the fallback banner, from the switch on (the cooldown keeps the small model at least 10 s)
RESTORED_SHOW_S = 4.0
STALE_S = 1.5               # node alert / prompt older than this (modeld stopped writing): not shown
HEARTBEAT_S = 1.0
POLL_S = 0.1
ATTACH_NOTICE_S = 20.0      # modeld started and the node never attached: one fallback notice

# event names added by patch 0009 to cereal/log.capnp (OnroadEvent.EventName) and events.py
FALLBACK, RESTORED, DRIVER_ALERT, PROMPT = "intelNodeFallback", "intelNodeRestored", "intelDriverAlert", "intelInterventionPrompt"
EVENT_NAMES = (FALLBACK, RESTORED, DRIVER_ALERT, PROMPT)

# why intel_remote left the node -> the second alert line. Keys: safety.FALLBACK_KINDS (node integrity codes) and the comma-side causes.
REASON_TEXT = {
    "frozen_camera": "Camera image frozen",
    "frozen_output": "Node output frozen",
    "plan_jump": "Node plan jumped",
    "state_drift": "Node model state drifted",
    "range": "Node output out of range",
    "plan_backward": "Node plan went backward",
    "camera_degraded": "Camera degraded",
    "plan_anchor": "Node plan left the car",
    "late": "Node too slow (deadline misses)",
    "link_lost": "Node link lost",
    "link_corrupted": "Node link corrupted",
    "node_error": "Node refused frames",
    "invalid_output": "Node output not finite",
    "cooldown": "Node in cooldown",
    "not_connected": "Node not connected",
    "link": "Node link not ready",
    "error": "Node error",
}
MAX_TEXT = 40

ALERT_CLASSES = ("HOR", "EOR", "DCA")         # driverchannel.ALERT_CLASSES; code = index + 1, 0 = none
ALERT_TEXT = {"HOR": "Hold the steering wheel.", "EOR": "Watch the road.", "DCA": "Take control now."}
ALERT_NAME = {"HOR": "Node: hands-on request", "EOR": "Node: eyes-on request", "DCA": "Node: direct control alert"}
MODAL_BITS = {"visual": 1, "acoustic": 2, "haptic": 4}
# learning.INTERVENTION_CATEGORIES without "Unknown" (that one only comes from the 30 s timeout); test_hmi.py keeps them equal
PROMPT_CHOICES = ("Preference", "Discomfort", "Critical", "Navigation")
PROMPT_TEXT = "Why did you take over?"

# stock sounds only, none louder than the stock lane-departure / steering-limit prompts
SOUNDS = ("none", "prompt", "promptRepeat")
STATUSES = ("normal", "userPrompt", "critical")

DEFAULT_SPEC = {
    FALLBACK: {"text1": "Intel node fallback", "text2": "On-device model driving", "status": "userPrompt", "sound": "none"},
    RESTORED: {"text1": "Intel node driving", "text2": "Back from the on-device model", "status": "normal", "sound": "none"},
    DRIVER_ALERT: {"text1": "Watch the road.", "text2": "Node: eyes-on request", "status": "userPrompt", "sound": "none"},
    PROMPT: {"text1": PROMPT_TEXT, "text2": " / ".join(PROMPT_CHOICES), "status": "normal", "sound": "none"},
}
CURRENT: dict[str, dict] = {}       # what selfdrived's HmiReader decided this cycle; events.py's callbacks read it


def alert_spec(name: str) -> dict:
    """Text, status and sound of the alert for event ``name`` this cycle (events.py's callback)."""
    return CURRENT.get(name) or DEFAULT_SPEC[name]


def _clip(s: str) -> str:
    return s if len(s) <= MAX_TEXT else s[:MAX_TEXT - 1] + "\u2026"


def fallback_text(reason: str, detail: str = "") -> str:
    """The node's reason -> the second line of the fallback alert."""
    text = REASON_TEXT.get(reason, REASON_TEXT["error"])
    if reason in ("camera_degraded", "link") and detail:
        text = f"{text}: {detail}"
    return _clip(text)


def miss_reason(exc: BaseException) -> str:
    """The cause behind a frame intel_remote counted as a miss (by exception class name: no import of the client here)."""
    names = {c.__name__ for c in type(exc).__mro__}
    if "DeadlineExceeded" in names or "TimeoutError" in names:
        return "late"
    if "NodeError" in names:
        return "node_error"
    return "link_lost"


def driver_alert_spec(cls: str, modalities) -> dict:
    """R171 class + modalities (``AlertEscalator.state``) -> alert. Visual first; the acoustic stage adds a stock prompt sound; DCA is
    red with the repeating stock prompt. No haptic channel on the comma four (``haptic`` is logged, not rendered)."""
    if cls == "DCA":
        return {"text1": ALERT_TEXT[cls], "text2": ALERT_NAME[cls], "status": "critical", "sound": "promptRepeat"}
    sound = "prompt" if "acoustic" in modalities else "none"
    return {"text1": ALERT_TEXT[cls], "text2": ALERT_NAME[cls], "status": "userPrompt", "sound": sound}


def encode(alert: dict | None, prompt: dict | None) -> list[int]:
    """The node's ``driver_hmi`` RESULT tensor (int32[4]): alert class code, modality bits, prompt id (-1: none), prompt seconds left x 10."""
    code = ALERT_CLASSES.index(alert["class"]) + 1 if alert else 0
    bits = sum(MODAL_BITS[m] for m in alert["modalities"]) if alert else 0
    pid = int(prompt["id"]) if prompt else -1
    left = int(round(10 * float(prompt.get("remaining_s") or 0.0))) if prompt else 0
    return [code, bits, pid, left]


def decode(vec) -> tuple[dict | None, dict | None]:
    """``encode`` inverted; anything malformed decodes as nothing to show."""
    try:
        code, bits, pid, left = (int(x) for x in list(vec)[:4])
    except (TypeError, ValueError):
        return None, None
    alert = None
    if 1 <= code <= len(ALERT_CLASSES):
        alert = {"class": ALERT_CLASSES[code - 1], "modalities": [m for m, b in MODAL_BITS.items() if bits & b] or ["visual"]}
    prompt = {"id": pid, "remaining_s": left / 10.0} if pid >= 0 and left > 0 else None
    return alert, prompt


def load_flags(env=None, path: Path | None = None) -> dict:
    """Defaults < the install's hmi_flags.json < INTEL_HMI_* environment ("1" / "0")."""
    env = os.environ if env is None else env
    flags = dict(DEFAULT_FLAGS)
    try:
        saved = json.loads(Path(path or FLAGS_FILE).read_text(encoding="utf-8"))
        flags.update({k: bool(saved[k]) for k in DEFAULT_FLAGS if isinstance(saved, dict) and k in saved})
    except (OSError, ValueError):
        pass
    for k, var in FLAG_ENV.items():
        if env.get(var) in ("0", "1"):
            flags[k] = env[var] == "1"
    return flags


def _write_json(path: Path, obj: dict) -> bool:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(obj), encoding="utf-8")
        os.replace(tmp, path)
        return True
    except OSError:
        return False


class HmiWriter:
    """modeld side (intel_remote). Never raises: a failing write only costs the driver line, never a model frame."""

    def __init__(self, path: str | Path | None = None, answer_path: str | Path | None = None, clock=time.monotonic):
        self.path = Path(path or os.getenv("INTEL_HMI_PATH", STATE_PATH))
        self.answer_path = Path(answer_path or os.getenv("INTEL_HMI_ANSWER_PATH", ANSWER_PATH))
        self.clock = clock
        self.state = {"v": 1, "t": clock(), "mode": "detached", "prev_mode": None, "switch_seq": 0, "switch_t": None,
                      "reason": None, "text": "", "alert": None, "prompt": None}
        self._last_write = float("-inf")
        self._written: str | None = None

    def _switch(self, mode: str, **kw) -> None:
        s = self.state
        s.update(prev_mode=s["mode"], mode=mode, switch_seq=s["switch_seq"] + 1, switch_t=self.clock(), alert=None, prompt=None, **kw)
        self.flush(force=True)

    def fallback(self, reason: str, detail: str = "") -> None:
        """The comma four left the node (or never reached it). One switch per fallback: later calls until ``attached`` are ignored."""
        if self.state["mode"] != "fallback":
            self._switch("fallback", reason=reason, text=fallback_text(reason, detail))

    def attached(self) -> None:
        if self.state["mode"] != "node":
            self._switch("node", reason=None, text="")

    def node_hmi(self, vec) -> None:
        """The ``driver_hmi`` tensor of the latest RESULT (None: the node had nothing to show)."""
        alert, prompt = decode(vec) if vec is not None else (None, None)
        self.state.update(alert=alert, prompt=prompt)
        self.flush()

    def flush(self, force: bool = False) -> None:
        now = self.clock()
        body = json.dumps({k: v for k, v in self.state.items() if k != "t"}, sort_keys=True)
        if not force and body == self._written and now - self._last_write < HEARTBEAT_S:
            return
        self.state["t"] = now
        if _write_json(self.path, self.state):
            self._written, self._last_write = body, now

    def take_answer(self) -> dict | None:
        """The driver's answer to the prompt shown now, as the node's sensor-channel datagram (``DriverChannel.answer``), or None.
        The answer file is consumed; one naming another prompt or an unknown category is dropped."""
        try:
            raw = self.answer_path.read_text(encoding="utf-8")
        except OSError:
            return None
        try:
            self.answer_path.unlink()
        except OSError:
            pass
        try:
            a = json.loads(raw)
            iid, cat = int(a["id"]), str(a["category"])
        except (ValueError, KeyError, TypeError):
            return None
        if cat not in PROMPT_CHOICES:
            return None
        return {"source": "intervention_category", "id": iid, "category": cat}


class HmiReader:
    """selfdrived side: which of the four events to add this cycle. ``CURRENT`` carries their text to events.py."""

    def __init__(self, path: str | Path | None = None, flags: dict | None = None, poll_s: float = POLL_S):
        self.path = Path(path or os.getenv("INTEL_HMI_PATH", STATE_PATH))
        self.flags = flags if flags is not None else load_flags()
        self.poll_s = poll_s
        self.state: dict | None = None
        self._mtime: int | None = None
        self._next_poll = float("-inf")

    def _poll(self, now: float) -> None:
        if now < self._next_poll:
            return
        self._next_poll = now + self.poll_s
        try:
            mtime = self.path.stat().st_mtime_ns
            if mtime != self._mtime:
                state = json.loads(self.path.read_text(encoding="utf-8"))
                self.state, self._mtime = (state if isinstance(state, dict) else None), mtime
        except (OSError, ValueError):
            self.state, self._mtime = None, None

    def update(self, now: float, standstill: bool, other_alert: bool) -> list[str]:
        """``now``: time.monotonic() (same clock as modeld's). ``other_alert``: an alert other than the prompt is showing."""
        self._poll(now)
        CURRENT.clear()
        s, out = self.state, []
        if not s:
            return out
        sw = s.get("switch_t")
        if self.flags["fallback"] and isinstance(sw, (int, float)) and now >= sw:
            if s.get("mode") == "fallback" and now - sw < FALLBACK_SHOW_S:
                CURRENT[FALLBACK] = {**DEFAULT_SPEC[FALLBACK], "text2": s.get("text") or DEFAULT_SPEC[FALLBACK]["text2"]}
                out.append(FALLBACK)
            elif s.get("mode") == "node" and now - sw < RESTORED_SHOW_S:
                text2 = DEFAULT_SPEC[RESTORED]["text2"] if s.get("prev_mode") == "fallback" else "Connected"
                CURRENT[RESTORED] = {**DEFAULT_SPEC[RESTORED], "text2": text2}
                out.append(RESTORED)
        t = s.get("t")
        fresh = isinstance(t, (int, float)) and 0.0 <= now - t <= STALE_S and s.get("mode") == "node"
        alert = s.get("alert") if fresh and isinstance(s.get("alert"), dict) else None
        if alert is not None and alert.get("class") not in ALERT_CLASSES:
            alert = None
        if self.flags["r171"] and alert is not None:
            CURRENT[DRIVER_ALERT] = driver_alert_spec(alert["class"], alert.get("modalities") or ())
            out.append(DRIVER_ALERT)
        prompt = s.get("prompt") if fresh and isinstance(s.get("prompt"), dict) else None
        if (self.flags["prompt"] and prompt is not None and float(prompt.get("remaining_s") or 0) > 0 and standstill
                and alert is None and not other_alert and not (set(out) & {FALLBACK, RESTORED})):
            CURRENT[PROMPT] = dict(DEFAULT_SPEC[PROMPT])
            out.append(PROMPT)
        return out


def answer(category: str, state_path: str | Path | None = None, answer_path: str | Path | None = None) -> dict:
    """Answer the prompt the comma four shows now (``python -m intel_chestnut.hmi answer Critical``); modeld forwards it to the node."""
    if category not in PROMPT_CHOICES:
        raise ValueError(f"category must be one of {PROMPT_CHOICES}, got {category!r}")
    state = json.loads(Path(state_path or os.getenv("INTEL_HMI_PATH", STATE_PATH)).read_text(encoding="utf-8"))
    prompt = state.get("prompt") if isinstance(state, dict) else None
    if not isinstance(prompt, dict):
        raise LookupError("no intervention prompt is pending")
    msg = {"id": int(prompt["id"]), "category": category}
    if not _write_json(Path(answer_path or os.getenv("INTEL_HMI_ANSWER_PATH", ANSWER_PATH)), msg):
        raise OSError("could not write the answer file")
    return msg


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) == 2 and argv[0] == "answer":
        try:
            print(json.dumps(answer(argv[1])))
            return 0
        except (OSError, ValueError, LookupError, KeyError) as e:
            print(f"intel_chestnut.hmi: {e}", file=sys.stderr)
            return 1
    if argv == ["status"]:
        try:
            print(Path(os.getenv("INTEL_HMI_PATH", STATE_PATH)).read_text(encoding="utf-8"))
            print(json.dumps({"flags": load_flags()}))
            return 0
        except OSError as e:
            print(f"intel_chestnut.hmi: {e}", file=sys.stderr)
            return 1
    print(f"usage: python -m intel_chestnut.hmi status | answer {{{','.join(PROMPT_CHOICES)}}}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
