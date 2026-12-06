"""Supervised low-speed parking mode (Intel Chestnut overlay patch 0004, constructed only when the car port sets the parking
safety flag).

The driver engages it from standstill in D or R with a fresh parking request and a press of the dedicated parking signal, a
steering-wheel button or stalk that the car port reports as a PARKING_SIGNAL_BUTTON event and the panda parking safety mode checks
too (user decision D-11). No other input engages it, the brake release included: while the car port has no confirmed signal
configured, parking can never engage. Profile B only (openpilot longitudinal). While engaged openpilot steers below
0.3 m/s, at standstill and in reverse by tracking the steering angle of the requested curvature, the speed is capped, and the
truck only moves while the driver holds the hold-to-run control: without a fresh hold it brakes to a stop and holds.
Gear changes are the driver's (prompted by the requester when the leg's direction does not match the gear).

The request is a JSON object written atomically (temp file + rename) at >= 20 Hz to REQUEST_PATH:
  {"seq": int, "t_ns": CLOCK_MONOTONIC ns, "engage": bool, "hold": bool, "direction": 1 | -1, "v": m/s, "curvature": 1/m}
"""
import json
import math
import os
import stat
import threading
import time
from dataclasses import dataclass

REQUEST_PATH = os.environ.get("INTEL_PARKING_REQUEST", "/dev/shm/intel_parking.json")
PARKING_SAFETY_FLAG = 2       # opendbc RivianSafetyFlags.PARKING, the panda parking safety mode
PARKING_SIGNAL_BUTTON = "altButton2"  # the ButtonEvent type the car port emits for a press of the dedicated parking signal

V_CAP = 5.0 / 3.6             # m/s, the requested speed is clipped to this
V_EXIT = 7.0 / 3.6            # m/s, parking disengages above this (the panda parking mode exits above 2.0 m/s)
MAX_CURVATURE = 0.18          # 1/m (openpilot's clip is 0.2)
MAX_CURVATURE_RATE = 0.12     # 1/m per s
ACCEL_MAX = 0.6               # m/s^2, also the panda parking limit
ACCEL_MIN = -2.5              # m/s^2
ACCEL_STOP = -2.5             # m/s^2 while moving without a valid hold
ACCEL_STANDSTILL = -1.0       # m/s^2 commanded while held at standstill
SPEED_KP = 1.0                # (m/s^2) per (m/s) of speed error
ANGLE_KP = 0.02               # normalized torque per degree of steering-wheel angle error
ANGLE_KD = 0.002              # normalized torque per deg/s of steering-wheel rate
DRIVER_TORQUE_EXIT = 2.0      # Nm on the steering wheel ends parking (the panda parking mode ends it at 2.5 Nm)
HOLD_TIMEOUT = 0.15           # s: an older request does not count as held
EXIT_TIMEOUT = 1.0            # s: an older request (writer gone) disengages
READ_PERIOD = 0.05            # s between reads of the request file, by the reader thread while armed
MAX_REQUEST_BYTES = 1024      # a larger request file is rejected
DT_CTRL = 0.01


def parking_supported(CP) -> bool:
  return CP.brand == "rivian" and CP.openpilotLongitudinalControl and len(CP.safetyConfigs) > 0 and \
         bool(CP.safetyConfigs[0].safetyParam & PARKING_SAFETY_FLAG)


@dataclass(frozen=True)
class ParkingRequest:
  seq: int
  t_ns: int
  engage: bool
  hold: bool
  direction: int
  v: float
  curvature: float


def parse_request(text: str) -> ParkingRequest | None:
  """A well-formed request, or None. Nothing is guessed: a missing or mistyped field rejects the whole request."""
  try:
    d = json.loads(text)
  except ValueError:
    return None
  if not isinstance(d, dict):
    return None
  ints = ("seq", "t_ns", "direction")
  if not all(type(d.get(k)) is int for k in ints) or not all(type(d.get(k)) is bool for k in ("engage", "hold")):
    return None
  if not all(type(d.get(k)) in (int, float) and math.isfinite(d[k]) for k in ("v", "curvature")):
    return None
  if d["direction"] not in (1, -1) or d["v"] < 0.:
    return None
  return ParkingRequest(d["seq"], d["t_ns"], d["engage"], d["hold"], d["direction"], float(d["v"]), float(d["curvature"]))


def read_request_file(path: str) -> ParkingRequest | None:
  """One bounded read: only a regular file of at most MAX_REQUEST_BYTES is parsed. A symlink, a FIFO or a larger file gives None."""
  flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
  try:
    fd = os.open(path, flags)
  except OSError:
    return None
  try:
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_REQUEST_BYTES:
      return None
    data = b""
    while len(data) <= MAX_REQUEST_BYTES:
      chunk = os.read(fd, MAX_REQUEST_BYTES + 1 - len(data))
      if not chunk:
        break
      data += chunk
    if len(data) > MAX_REQUEST_BYTES:
      return None
    return parse_request(data.decode())
  except (OSError, ValueError):
    return None
  finally:
    os.close(fd)


class RequestReader:
  """period > 0: a daemon thread reads the file every period while armed and waits on an Event while disarmed (no file calls);
  get() only returns the in-memory result and never touches the filesystem. period = 0: get() reads synchronously (unit tests)."""
  def __init__(self, path: str = REQUEST_PATH, period: float = READ_PERIOD):
    self.path = path
    self.period = period
    self.period_ns = int(period * 1e9)
    self.last_read_ns: int | None = None
    self.request: ParkingRequest | None = None
    self.latest: ParkingRequest | None = None  # written by the thread only
    self.armed = threading.Event()
    self.thread: threading.Thread | None = None
    if period > 0:
      self.thread = threading.Thread(target=self.run, name="parking_request_reader", daemon=True)
      self.thread.start()

  def set_armed(self, armed: bool) -> None:
    if armed:
      self.armed.set()
    else:
      self.armed.clear()
      self.latest = None

  def run(self) -> None:
    try:
      os.nice(10)
    except (AttributeError, OSError):
      pass
    while True:
      self.armed.wait()
      self.latest = read_request_file(self.path)
      time.sleep(self.period)

  def get(self, now_ns: int) -> tuple[ParkingRequest | None, float]:
    """(latest request, its age in s). A request from the future, or older than the last one, is not accepted."""
    read = False
    if self.thread is not None:
      read, req = True, self.latest
    elif self.last_read_ns is None or now_ns - self.last_read_ns >= self.period_ns:
      self.last_read_ns = now_ns
      read, req = True, read_request_file(self.path)
    if read:
      if req is None:
        self.request = None
      elif req.t_ns <= now_ns and (self.request is None or req.t_ns >= self.request.t_ns):
        self.request = req
    if self.request is None:
      return None, math.inf
    return self.request, (now_ns - self.request.t_ns) * 1e-9


@dataclass(frozen=True)
class EngagementStep:
  engage: bool = False        # add an ENABLE event (dedicated parking signal pressed at standstill with a fresh parking request)
  cancel: bool = False        # add a USER_DISABLE event
  suppress_reverse: bool = False  # drop reverseGear / wrongGear for this frame (reverse is a parking gear)
  suppress_pcm: bool = False      # drop pcmDisable for this frame (stock ACC is not engaged while parking)
  reason: str = ""


class ParkingEngagement:
  """selfdrived side: when parking engages, which disengage events it may drop, and when it disengages.
  Only a press of the dedicated parking signal engages it. After any end of parking the requester must also withdraw engage
  once before parking can engage again."""
  def __init__(self, reader: RequestReader | None = None):
    self.reader = reader or RequestReader()
    self.active = False
    self.need_withdraw = False
    self.gear_dir_prev = 0

  def update(self, now_ns: int, enabled: bool, cruise_enabled: bool, standstill: bool, v_ego: float, gear_dir: int,
             signal_pressed: bool, gas: bool, driver_torque: float = 0.) -> EngagementStep:
    """signal_pressed: a press of the dedicated parking signal this frame (a PARKING_SIGNAL_BUTTON event). Brake presses are not
    handled here: selfdrived's pedalPressed already disengages on every rising edge. driver_torque: steering torque in Nm."""
    self.reader.set_armed(self.active or self.need_withdraw or
                          (not enabled and not cruise_enabled and standstill and gear_dir in (1, -1) and not gas))
    req, age = self.reader.get(now_ns)
    if req is not None and not req.engage:
      self.need_withdraw = False
    fresh = req is not None and req.engage and age <= HOLD_TIMEOUT and not self.need_withdraw
    gear_ok = gear_dir in (1, -1)
    if self.active and not enabled:
      self.active = False
      self.need_withdraw = True

    if self.active:
      reason = ""
      if req is None or not req.engage:
        reason = "request withdrawn"
      elif age > EXIT_TIMEOUT:
        reason = "request stale"
      elif v_ego > V_EXIT:
        reason = "speed above parking limit"
      elif not gear_ok:
        reason = "gear not D or R"
      elif gear_dir != self.gear_dir_prev and not standstill:
        reason = "gear changed while moving"
      elif gas:
        reason = "accelerator pressed"
      elif cruise_enabled:
        reason = "stock ACC engaged"
      elif abs(driver_torque) > DRIVER_TORQUE_EXIT:
        reason = "driver steered"
      self.gear_dir_prev = gear_dir
      if reason:
        self.active = False
        self.need_withdraw = True
        return EngagementStep(cancel=True, reason=reason)
      return EngagementStep(suppress_reverse=gear_dir == -1, suppress_pcm=True)

    if enabled or cruise_enabled or not (standstill and gear_ok and fresh) or gas:
      return EngagementStep()
    if signal_pressed:
      self.active = True
      self.gear_dir_prev = gear_dir
      return EngagementStep(engage=True, suppress_reverse=gear_dir == -1, suppress_pcm=True, reason="engaged")
    return EngagementStep()


@dataclass(frozen=True)
class ControlStep:
  active: bool = False        # parking owns lateral and longitudinal this frame
  lat_active: bool = False
  moving_allowed: bool = False
  torque: float = 0.
  accel: float = 0.
  curvature: float = 0.
  angle_deg: float = 0.
  hold_reason: str = ""


def parking_engaged(enabled: bool, cruise_enabled: bool) -> bool:
  """With pcmCruise, normal engagement follows stock ACC, so enabled without stock ACC is the parking engagement."""
  return enabled and not cruise_enabled


class ParkingController:
  """controlsd side: steering-angle tracking of the requested curvature and hold-to-run speed control."""
  def __init__(self, reader: RequestReader | None = None):
    self.reader = reader or RequestReader()
    self.curvature = 0.
    self.last_engage_ns: int | None = None

  def reset(self, curvature: float = 0.) -> None:
    self.curvature = curvature

  def update(self, now_ns: int, engaged: bool, v_ego: float, standstill: bool, gear_dir: int, steering_angle_deg: float,
             steering_rate_deg: float, curvature_now: float, steer_angle_from_curvature) -> ControlStep:
    """steer_angle_from_curvature(curvature) -> steering-wheel degrees (the vehicle model with the angle offset).
    Parking acts only while engaged, at most V_EXIT, and within EXIT_TIMEOUT of a parking request with engage (so with no
    requester it never acts). Then it always owns longitudinal, and anything wrong with the request stops and holds the truck.
    Not engaged or above V_EXIT: the reader is disarmed and nothing is read."""
    if not engaged or v_ego > V_EXIT:
      self.reader.set_armed(False)
      self.reset(curvature_now)
      return ControlStep()
    self.reader.set_armed(True)
    req, age = self.reader.get(now_ns)
    if req is not None and req.engage and age <= EXIT_TIMEOUT:
      self.last_engage_ns = now_ns
    recent = self.last_engage_ns is not None and now_ns - self.last_engage_ns <= EXIT_TIMEOUT * 1e9
    if not recent:
      self.reset(curvature_now)
      return ControlStep()
    if req is None or not req.engage or age > EXIT_TIMEOUT or gear_dir not in (1, -1):
      self.reset(curvature_now)
      accel = ACCEL_STANDSTILL if standstill else ACCEL_STOP
      return ControlStep(active=True, accel=accel, curvature=curvature_now, hold_reason="no valid parking request")

    target = float(min(max(req.curvature, -MAX_CURVATURE), MAX_CURVATURE))
    step = MAX_CURVATURE_RATE * DT_CTRL
    self.curvature = float(min(max(target, self.curvature - step), self.curvature + step))
    angle_des = float(steer_angle_from_curvature(self.curvature))
    torque = ANGLE_KP * (angle_des - steering_angle_deg) - ANGLE_KD * steering_rate_deg
    torque = float(min(max(torque, -1.), 1.))

    hold_reason = ""
    if not req.hold:
      hold_reason = "hold-to-run released"
    elif age > HOLD_TIMEOUT:
      hold_reason = "request stale"
    elif req.direction != gear_dir:
      hold_reason = "gear does not match the leg"
    elif v_ego > V_CAP:
      hold_reason = "speed above cap"

    if hold_reason:
      accel = ACCEL_STANDSTILL if standstill else ACCEL_STOP
    else:
      accel = SPEED_KP * (min(req.v, V_CAP) - v_ego)
      accel = float(min(max(accel, ACCEL_MIN), ACCEL_MAX))
    return ControlStep(True, True, not hold_reason, torque, accel, self.curvature, angle_des, hold_reason)


def drop_events(events, names) -> None:
  """Remove every non-static occurrence of the named events from a selfdrived Events object."""
  events.events = [e for e in events.events if e not in names or e in events.static_events]


def now_ns() -> int:
  return time.monotonic_ns()
