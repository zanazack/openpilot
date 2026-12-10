"""Lateral control only up to 80 mph (intel_chestnut decision D-26, requirement ST-06; IIHS / UN R171).

* Above V_CAP lateral control does not start (refused with an alert); it is available again below V_RESUME (hysteresis).
* Lateral that is already on when the speed passes V_CAP gets a take-over alert (visual + audible, escalating after ESCALATE_S),
  keeps full steering for WARN_S, then its torque ramps linearly to zero over RAMP_S and lateral ends: never a torque step.
* openpilot stays enabled throughout: only lateral is held off. Disengaging would make controlsd cancel the stock ACC
  (cruiseControl.cancel) and a no-entry would refuse it; this never touches the stock ACC and never commands gas or brake.

Below V_CAP with lateral never held off, ``update`` returns the caller's lat_active and a scale of exactly 1.0: controls are unchanged.
INTEL_SPEED_CAP=0 turns it off at run time.
"""
import os
from dataclasses import dataclass

MPH = 0.44704
V_CAP = 80 * MPH          # 35.76 m/s
V_RESUME = 78 * MPH       # 34.87 m/s
WARN_S = 3.0              # as long as openpilot's own soft-disable warning (selfdrived/state.py SOFT_DISABLE_TIME)
ESCALATE_S = 1.5          # orange + prompt, then red + repeating prompt
RAMP_S = 1.0              # torque ramp to zero after the warning
GRACE_S = WARN_S + RAMP_S

OK, TAKEOVER, RAMP, BLOCKED = "ok", "takeover", "ramp", "blocked"
RESUMED_SHOW_S = 2.0


def speed_cap_enabled() -> bool:
  return os.environ.get("INTEL_SPEED_CAP", "1") != "0"


@dataclass
class SpeedCapState:
  phase: str
  lat_active: bool
  torque_scale: float
  t_left: float            # seconds until lateral ends (TAKEOVER / RAMP), else 0
  escalated: bool
  resumed: bool            # lateral became available again within RESUMED_SHOW_S


LAST = SpeedCapState(OK, False, 1.0, 0.0, False, False)    # for the alert callbacks in events.py (same process)


class SpeedCap:
  def __init__(self):
    self.phase = OK
    self.over = False
    self.since = 0.0
    self.lat_prev = False
    self.resumed_t: float | None = None

  def update(self, now: float, v_ego: float, lat_active: bool, lat_prev: bool | None = None) -> SpeedCapState:
    """``now``: seconds (monotonic); ``lat_active``: what openpilot would do without the cap; ``lat_prev``: whether lateral was
    actually active on the previous cycle (default: this cap's own previous output; selfdrived passes carControl.latActive)."""
    global LAST
    was_on = self.lat_prev if lat_prev is None else lat_prev
    if v_ego > V_CAP:
      self.over = True
    elif v_ego < V_RESUME:
      self.over = False

    if self.phase == OK and self.over:
      self.phase, self.since = (TAKEOVER if was_on else BLOCKED), now
    elif self.phase == TAKEOVER:
      if not self.over:
        self.phase = OK                                  # back below 78 mph within the warning: steering continues
      elif now - self.since >= WARN_S:
        self.phase = RAMP
    if self.phase == RAMP and now - self.since >= GRACE_S:
      self.phase = BLOCKED
    if self.phase == BLOCKED and not self.over:
      self.phase, self.resumed_t = OK, now

    scale, t_left = 1.0, 0.0
    if self.phase == RAMP:
      scale = max(0.0, 1.0 - (now - self.since - WARN_S) / RAMP_S)
    if self.phase in (TAKEOVER, RAMP):
      t_left = max(0.0, GRACE_S - (now - self.since))
    out_lat = lat_active and self.phase != BLOCKED
    self.lat_prev = out_lat
    resumed = self.resumed_t is not None and now - self.resumed_t < RESUMED_SHOW_S
    LAST = SpeedCapState(self.phase, out_lat, scale, t_left,
                         self.phase in (TAKEOVER, RAMP) and now - self.since >= ESCALATE_S, resumed)
    return LAST


def alert_spec(kind: str) -> dict:
  """Text, status and sound of the speed-cap alerts (events.py callbacks); stock sounds only."""
  s = LAST
  if kind == "takeover":
    if s.escalated:
      return {"text1": "TAKE OVER: ABOVE 80 MPH", "text2": f"Steering ends in {s.t_left:.0f} s", "status": "critical", "sound": "promptRepeat"}
    return {"text1": "Take over: above 80 mph", "text2": f"Steering ends in {s.t_left:.0f} s", "status": "userPrompt", "sound": "prompt"}
  if kind == "off":
    return {"text1": "Speed above 80 mph: steering not available", "text2": "Below 78 mph steering is available again",
            "status": "userPrompt", "sound": "none"}
  return {"text1": "Steering available again", "text2": "Below 78 mph", "status": "normal", "sound": "none"}
