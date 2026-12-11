"""Remote big-model backend for openpilot's modeld, served by an Intel compute node.

Drop-in for ``ModelState`` in ``selfdrive/modeld/modeld.py``: same ``run(bufs, transforms, inputs,
after_enqueue)`` signature and the same ``chestnut`` flag, so modeld's existing "big model failed,
fall back to the small on-device model" path covers the node too.

Safety posture: this only replaces the *perception/plan* network. Controls, driver monitoring and the
panda safety firmware are untouched and still bound every actuator command.
"""
import json
import os
import socket
import threading
import time
from typing import Mapping

import numpy as np

from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.modeld.parse_model_outputs import Parser
from openpilot.system.camerad.cameras.nv12_info import get_nv12_info

from intel_chestnut.camhealth import code_names
from intel_chestnut.client import FallbackGovernor, IntelNodeClient, NodeError
from intel_chestnut.commalink import LinkGuard
from intel_chestnut.hazard_hmi import HazardClient
from intel_chestnut.hmi import ATTACH_NOTICE_S, HmiWriter, miss_reason
from intel_chestnut.profiles import client_limits
from intel_chestnut.protocol import FRAME_ID, FRAME_ID_MODE, HEADER, MAGIC, DeadlineExceeded, MsgType, ProtocolError
from intel_chestnut.safety import CODE_KIND
from intel_chestnut.warp import Nv12Geometry
from intel_chestnut.protocol import BOOT_CLOCK, boot_ns, wall_ns

# "warped": warp on the comma four with the on-device small model's warp (393 KB/frame; the mode to use over
# USB-Ethernet). "nv12": send raw frames and warp on the node (~7 MB/frame at full res; needs >1 GbE or a lab link).
INPUT_MODE = os.getenv("INTEL_NODE_INPUT", "warped")
# The node keeps the recurrent hidden state itself; not sending it shrinks the reply from 74 KB to 8 KB (INTEL_NODE_TRIM=0 to disable).
TRIM_REPLY = os.getenv("INTEL_NODE_TRIM", "1") != "0"
# Observation only (KPI gaps G-01, G-02, G-19); nothing below changes what is sent to the model or what modeld publishes.
# Clocks: camerad stamps frames with nanos_since_boot (CLOCK_BOOTTIME), so every frame age and duration here is CLOCK_BOOTTIME
# (protocol.boot_ns); the link's deadlines stay on perf_counter (CLOCK_MONOTONIC); the clock offset relates the two hosts'
# CLOCK_REALTIME. Every record names its clock.
# capture_ns: modeld's main camera frame meta_main.timestamp_eof (the value camerad also logs as roadCameraState.timestampEof), sent
# as-is in the INFER header.
CAPTURE_SOURCE = "meta_main.timestamp_eof"
CAPTURE_CLOCK = "CLOCK_BOOTTIME"
# Clock offset at each attach (the link is idle then): PINGs, the best round trip's half is the error bound. The whole measurement is
# bounded so it can never delay an attach noticeably; past the bound the offset is reported unknown.
CLOCK_SAMPLES = 8
CLOCK_SAMPLE_S = 0.1
CLOCK_TOTAL_S = 0.3
CLOCK_OFFSET_CLOCKS = "node CLOCK_REALTIME minus comma CLOCK_REALTIME"
# the comma four's CLOCK_REALTIME before a GPS / NTP fix starts near its build date (docs/OFFLINE.md D-3): before this it is not valid
REALTIME_VALID_AFTER_NS = 1_704_067_200 * 10**9  # 2024-01-01
# Re-attach probing after the cooldown: first attempt when it ends, then 1 s, then every 2 s (systemd restarts the node in 3-15 s).
PROBE_MIN_S = 1.0
PROBE_MAX_S = 2.0
# Bound on each warm-up frame of a background first attach: the node warms its device before HELLO, so a node that cannot answer
# a frame in this time is hung, and the probe backs off and tries again instead of waiting on it.
ATTACH_FRAME_S = 2.0
# Deadline for a HELLO whose profile has no deadline_ms (decision D-31, kept on purpose): stricter than both profiles (A 42, B 40 ms),
# so a node that does not state its deadline is held to a tighter one than any it could have named. Not a profile value.
HELLO_DEFAULT_DEADLINE_MS = 35.0
# the node's UDP sensor channel (intel_radar_shadow uses it too): DV-03 answers go there
SENSOR_PORT = int(os.getenv("INTEL_NODE_SENSOR_PORT", "5601"))
ANSWER_POLL_S = 0.5

# Shadow warm-up (every attach and re-attach). The attach resets the node's recurrent state, and a cold state's first plans are
# not yet the model's view of the road: switching to them at once is what made "plan jumped" right after an attach, the trip,
# the cooldown and the next reset. So after the reset the node gets the real frames while the on-device model stays in
# control; its results are checked, never used, and an integrity code then does not trip the governor. The switch happens
# once SHADOW_MIN_FRAMES frames went out and the last SHADOW_CLEAN_FRAMES came back clean (in time, finite, no integrity
# code); past SHADOW_MAX_FRAMES without that the node is held off by the cooldown and probed again. After the switch every
# check applies exactly as before. INTEL_NODE_SHADOW_FRAMES=0 restores the immediate switch.
SHADOW_CLEAN_FRAMES = 10
# The node's OutputMonitor (intel_chestnut.safety, warmup 60) arms plan_backward and state_drift on a session's 61st frame and
# plan_jump on its 62nd (it scores frame-to-frame changes). 60 + 1 + SHADOW_CLEAN_FRAMES puts every clean frame after that, so "clean"
# includes the node's plan checks, not only timing and finiteness. Cold-state plans stayed backward for 32 frames after a reset on the
# truck (flight_20261210_223904): 71 frames is 2.2x that.
NODE_MONITOR_WARMUP = 60
SHADOW_MIN_FRAMES = int(os.getenv("INTEL_NODE_SHADOW_FRAMES", str(NODE_MONITOR_WARMUP + 1 + SHADOW_CLEAN_FRAMES)))  # 71: 3.55 s at 20 Hz
SHADOW_MAX_FRAMES = 200  # 10 s


class IntelNodeUnavailable(RuntimeError):
  pass


def check_nv12_geometry(geom_size: int, buf_size: int) -> str:
  """'' when the NV12 image fits the camera buffer, else why not. camerad pads the road buffer (1344x760: planes
  1,622,016 B in a 2,428,928 B buffer), so a buffer larger than the planes is normal; only a smaller one is refused."""
  if geom_size <= 0:
    return f"NV12 geometry is empty ({geom_size} B)"
  if geom_size > buf_size:
    return f"camera buffer {buf_size} B is smaller than the NV12 planes {geom_size} B"
  return ""


def effective_deadline_ms(profile_ms: float, env_value: str | None) -> float:
  """INTEL_NODE_DEADLINE_MS may only tighten the node profile's deadline; a larger, malformed or non-positive value is ignored."""
  try:
    env_ms = float(env_value) if env_value is not None else None
  except ValueError:
    env_ms = None
  if env_ms is None or not np.isfinite(env_ms) or env_ms <= 0:
    return float(profile_ms)
  return min(float(profile_ms), env_ms)


class IntelRemoteModelState:
  chestnut = True  # reuse modeld's big-model flag and fallback handling
  vision_input_names = ('img', 'big_img')

  def __init__(self, cam_w: int, cam_h: int, addr: str, small=None, connect: bool = True):
    """connect=False (modeld): never touches the network here. The model starts detached and the first try_recover() starts the
    background probe, which attaches as soon as the node answers; until then modeld runs the on-device model."""
    host, _, port = addr.rpartition(':')
    self.addr = addr
    self.client = IntelNodeClient(host or addr, int(port) if host else 5599)
    self.small = small
    self.warped = INPUT_MODE == "warped" and small is not None
    stride, y_height, uv_height, size = get_nv12_info(cam_w, cam_h)
    self.geom = Nv12Geometry(cam_w, cam_h, stride, y_height, uv_height)
    # the node gets only the planes (count=geom.size below); a too-small buffer keeps the comma's own model driving
    self.geom_problem = check_nv12_geometry(self.geom.size, size)
    if self.geom_problem:
      cloudlog.error(f"intel node refused: {self.geom_problem}")
    self.frames = np.zeros((2, self.geom.size), dtype=np.uint8)
    self.tfm = np.zeros((2, 3, 3), dtype=np.float32)
    self.prev_desire = np.zeros(8, dtype=np.float32)
    # modeld sets this to (main, extra) VisionIPC frame ids before each run(): the node then tells a frozen camera (same picture, new
    # frame id) from one frame sent twice (same frame id: refused, logged, one miss)
    self.frame_ids: tuple[int, int] | None = None
    self.slices: dict = {}
    self.n_outputs = 0
    self.new_img_shape: tuple | None = None
    self.governor = FallbackGovernor()  # replaced by the profile's limits on the first attach
    self._last_stats = 0.0
    self._recovered = threading.Event()
    self.capture_ns = 0  # modeld sets it with frame_ids: the main camera frame's capture time, sent in the INFER header
    # CLOCK_BOOTTIME ns: (reason, fault, first miss of the episode) of a fallback not yet followed by an on-device modelV2; the first
    # miss after the last good RESULT; the last node RESULT run() returned to modeld
    self._fault: tuple[str, int, int] | None = None
    self._first_miss_ns = 0
    self._last_result_ns = 0
    self.client.stats_extra.update(capture_ns_source=CAPTURE_SOURCE, capture_ns_clock=CAPTURE_CLOCK)
    self._probing = False
    self._warm = False  # attached and warmed up once: later probes are re-attaches (connect + ping)
    self.parser = Parser()
    # driver-facing state for selfdrived (patch 0009): why the comma four left the node, the node's R171 alert and DV-03 prompt
    self.hmi = HmiWriter()
    # D-24 hazard detector: road frames to the node's detector port after each RESULT, its verdict to selfdrived (patch 0011)
    self.hazard = HazardClient(self.client.addr[0])
    self._t0 = time.monotonic()
    self._next_answer_poll = 0.0
    self._sensor_sock: socket.socket | None = None
    # comma-side link gate (commalink.py): adapter, gigabit, 192.168.77.1, a fast connect, 3 checks in a row, backoff after fallbacks
    self.link = LinkGuard(*self.client.addr)
    self._link_reason = ""
    if connect:
      if self.geom_problem:
        raise IntelNodeUnavailable(self.geom_problem)
      self._attach(self.client.connect())
      self.warmup()
      self.hmi.attached()

  def _attach(self, contract: dict) -> None:
    """Validate the first node's contract and take its limits. Re-attaches keep them (connect + ping only)."""
    slices = {k: slice(*v) for k, v in contract.get('output_slices', {}).items()}
    if not slices:
      raise IntelNodeUnavailable("node did not publish output_slices; convert the model with intel-chestnut convert")
    self.n_outputs = int(np.prod(contract['outputs']['outputs']['shape']))
    if self.warped:
      want = tuple(contract['inputs']['new_img']['shape'])
      if (2, 6, contract['model_h'] // 2, contract['model_w'] // 2) != want:
        raise IntelNodeUnavailable(f"unexpected new_img shape {want}")
      self.new_img_shape = want
    # the stricter of the local profile (INTEL_NODE_PROFILE, else the local copy of the one the node names) and the HELLO; env can only tighten
    prof = contract.get('profile')
    prof = dict(prof) if isinstance(prof, dict) else {}
    prof.setdefault('deadline_ms', HELLO_DEFAULT_DEADLINE_MS)
    self.limits, mismatches = client_limits(prof, os.getenv("INTEL_NODE_PROFILE") or None)
    for m in mismatches:
      cloudlog.warning(f"intel node profile mismatch: {m}")
    self.deadline_s = effective_deadline_ms(self.limits['deadline_ms'], os.getenv("INTEL_NODE_DEADLINE_MS")) / 1000.0
    self.governor = FallbackGovernor(self.limits['max_consecutive_misses'], 100, self.limits['max_miss_ratio'],
                                     self.limits['cooldown_s'])
    cloudlog.warning(f"intel node profile {prof.get('name', '?')}: deadline {self.deadline_s * 1e3:.0f} ms, limits {self.limits}")
    cloudlog.warning(f"intel node {self.addr} device={contract['device']} mode={'warped' if self.warped else 'nv12'} "
                     f"model={contract.get('model_checkpoint')}")
    self.slices = slices
    self.hazard.attach(contract)

  def warmup(self, deadline: float = 30.0) -> None:
    # first calls include GPU kernel JIT; allow them to be slow, then reset the recurrent state. Zero pictures, not the small model's
    # warp: a background attach must not touch the small model while modeld runs it. Each throw-away frame starts its own session
    # (reset), so the node never sees the identical warm-up pictures as a frozen camera.
    for _ in range(3):
      self.client.reset_state()
      self._call(np.zeros(8, np.float32), np.zeros(2, np.float32), np.zeros(2, np.float32), deadline=deadline,
                 tensors=self._warmup_tensors())
    self.measure_clock()
    self.client.reset_state()
    self.prev_desire[:] = 0
    self._warm = True

  def _down(self, reason: str, message: str, detail: str = "") -> IntelNodeUnavailable:
    """The exception modeld falls back on; the reason goes to the driver's screen first (intelNodeFallback)."""
    self.hmi.fallback(reason, detail)
    self.link.fallback()
    return IntelNodeUnavailable(message)

  def note_fallback(self) -> None:
    """modeld fell back on an exception run() did not raise itself: still one fallback notice (a repeat is ignored)."""
    self.hmi.fallback("error")
    self.link.fallback()

  def _hmi_tick(self) -> None:
    """Heartbeat for selfdrived, and the driver's DV-03 answer to the node's sensor channel (UDP, best effort)."""
    self.hmi.flush()
    now = time.monotonic()
    if now < self._next_answer_poll:
      return
    self._next_answer_poll = now + ANSWER_POLL_S
    msg = self.hmi.take_answer()
    if msg is None:
      return
    try:
      if self._sensor_sock is None:
        self._sensor_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
      payload = json.dumps(msg).encode()  # UDP sensor datagrams carry no CRC trailer (protocol.py)
      self._sensor_sock.sendto(HEADER.pack(MAGIC, int(MsgType.STATS), 0, 0, 0, 0, len(payload)) + payload,
                               (self.client.addr[0], SENSOR_PORT))
      cloudlog.warning(f"intel node: intervention {msg['id']} categorized {msg['category']}")
    except OSError as e:
      cloudlog.error(f"intel node: intervention answer not sent: {e}")

  def _warmup_tensors(self) -> dict:
    if not self.warped:
      return {'frames': np.zeros_like(self.frames), 'tfm': self.tfm, 'frame_geom': self.geom.as_array()}
    return {'new_img': np.zeros(self.new_img_shape, dtype=np.uint8)}

  def _frame_tensors(self) -> dict:
    ids = {}
    if self.frame_ids is not None and self.client.contract.get(FRAME_ID) == FRAME_ID_MODE:
      ids = {FRAME_ID: np.asarray(self.frame_ids, dtype=np.int64)}
    if not self.warped:
      return {'frames': self.frames, 'tfm': self.tfm, 'frame_geom': self.geom.as_array(), **ids}
    s = self.small
    s.copy_inputs()
    return {'new_img': s.run_warp(**s.warp_inputs).numpy().astype(np.uint8, copy=False), **ids}  # sent before the next warp: no copy

  def _call(self, desire, traffic_convention, action_t, deadline=None, tensors=None):
    out, _ = self.client.infer({
      **(tensors if tensors is not None else self._frame_tensors()),
      'desire': desire.astype(np.float32), 'traffic_convention': traffic_convention.astype(np.float32),
      'action_t': action_t.astype(np.float32)}, deadline_s=deadline if deadline is not None else self.deadline_s, trim=TRIM_REPLY,
      capture_ns=self._capture_header() if tensors is None else 0)
    return out

  def _capture_header(self) -> int:
    """The capture time as the u64 header field takes it; anything else (never expected from camerad) is sent as 0, never raised."""
    try:
      ns = int(self.capture_ns)
    except (TypeError, ValueError, OverflowError):
      return 0
    return ns if 0 <= ns < 1 << 64 else 0

  def measure_clock(self) -> None:
    """G-19 / PR-06, at each attach while the link is idle: node CLOCK_REALTIME minus this device's (client.clock_offset, at most
    CLOCK_TOTAL_S in all), with this device's CLOCK_REALTIME minus CLOCK_BOOTTIME at the same moment, so a capture_ns can be put on
    the node's clock, and whether this device's CLOCK_REALTIME was valid (offline before a fix it is not). Reported in STATS and one
    log line; nothing reads it back. A node without the PONG clock, a stepped clock or the time bound: "unknown", with the error."""
    keep = {k: v for k, v in self.client.stats_extra.items() if not k.startswith("clock_")}
    b0 = boot_ns()
    w = wall_ns()
    b1 = boot_ns()
    common = {"clock_offset_clocks": CLOCK_OFFSET_CLOCKS, "clock_realtime_valid": w >= REALTIME_VALID_AFTER_NS,
              "clock_offset_at_boot_ns": b1, "clock_realtime_minus_boottime_ns": w - (b0 + b1) // 2, "clock_boot_clock": BOOT_CLOCK}
    try:
      off = self.client.clock_offset(CLOCK_SAMPLES, CLOCK_SAMPLE_S, total_s=CLOCK_TOTAL_S)
    except (RuntimeError, ProtocolError, OSError, ValueError) as e:  # ClockJump is a RuntimeError, DeadlineExceeded an OSError
      self.client.stats_extra = {**keep, **common, "clock_offset_status": "unknown",
                                 "clock_offset_error": f"{type(e).__name__}: {e}"[:160]}
      cloudlog.warning(f"intel node clock offset unknown ({CLOCK_OFFSET_CLOCKS}): {e}")
      return
    self.client.stats_extra = {  # a new dict, not an update: health() may be iterating the old one
      **keep, **common, "clock_offset_status": "measured", "clock_offset_ms": off["offset_ms"],
      "clock_offset_error_ms": off["error_bound_ms"], "clock_offset_min_rtt_ms": off["min_rtt_ms"],
      "clock_offset_spread_ms": off["offset_spread_ms"], "clock_offset_samples": off["samples"]}
    cloudlog.warning(f"intel node clock offset {off['offset_ms']:+.3f} ms +- {off['error_bound_ms']:.3f} ms ({CLOCK_OFFSET_CLOCKS}; "
                     f"comma realtime valid: {common['clock_realtime_valid']}; best of {off['samples']} PINGs; observation only)")

  _shadow_n = -1  # shadow frames answered since the last attach; -1: not warming up
  _shadow_clean = 0  # consecutive clean shadow results
  _shadow_job = None  # the thread waiting on the node's answer to the last shadow frame

  def try_recover(self) -> bool:
    """While modeld runs the on-device model (from the start, or after a fallback): True once the node is (back) and attached.

    Probing happens in a background thread (reconnect + ping once the governor cooldown is over, then with backoff up to
    PROBE_MAX_S) so the 20 Hz loop of the fallback model is never blocked: no connect timeout is ever spent in it. The first
    attach of a drive also validates the contract and warms up, each frame bounded by ATTACH_FRAME_S. On success the node's
    recurrent state is reset (it last saw stale frames) and the desire edge detector is cleared.
    """
    if self._recovered.is_set():
      self._recovered.clear()
      self.client.reset_state()
      self.prev_desire[:] = 0
      if SHADOW_MIN_FRAMES > 0:  # cold recurrent state: warm it on real frames first, the on-device model stays in control
        self._shadow_n, self._shadow_clean, self._shadow_job = 0, 0, None
        cloudlog.warning("intel node attached; shadow warm-up before switching from the on-device model")
        self._hmi_tick()
        return False
      cloudlog.warning("intel node attached; switching from the on-device model")
      self.hmi.attached()
      return True
    if self._shadow_n >= 0:
      return self._shadow_ready()
    if self.geom_problem:
      self.hmi.fallback("error", self.geom_problem)
      self._hmi_tick()
      return False
    if not self._warm and time.monotonic() - self._t0 > ATTACH_NOTICE_S:
      if self._link_reason:
        self.hmi.fallback("link", self._link_reason)  # the startup alert names the link problem
      else:
        self.hmi.fallback("not_connected")
    self._hmi_tick()
    if not self._probing:
      self._probing = True
      threading.Thread(target=self._probe, daemon=True).start()
    return False

  def _probe(self) -> None:
    try:
      if self._warm:
        time.sleep(PROBE_MIN_S)  # also after a fallback that did not trip the cooldown (one bad frame): never straight back
      backoff = PROBE_MIN_S
      while True:
        wait = self.governor.cooldown_remaining_s()
        if wait > 0:
          time.sleep(min(wait, PROBE_MAX_S))
          continue
        if not self.link.check():  # not gigabit, no address (repaired here), node not answering fast, or still backing off
          if self.link.reason != self._link_reason:
            cloudlog.warning(f"intel node link not ready: {self.link.reason}")
          self._link_reason = self.link.reason
          time.sleep(PROBE_MIN_S)
          continue
        self._link_reason = ""
        try:
          contract = self.client.connect()
          self.client.ping(0.5)
          if not self._warm:  # first attach (modeld started without the node): every frame bounded, never the 30 s JIT allowance
            self._attach(contract)
            self.warmup(ATTACH_FRAME_S)  # ends with measure_clock
          else:
            self.measure_clock()
          if self.client.sock is None:  # a corrupted PONG closed the link: the same as a failed ping, probe again
            raise ConnectionError("node link closed while measuring the clock offset")
          self.governor.reset()
          self.link.attached()
          self._recovered.set()
          return
        except IntelNodeUnavailable as e:
          cloudlog.error(f"intel node refused: {e}")
          self.client.close()
        except (OSError, ConnectionError, DeadlineExceeded, TimeoutError, ProtocolError, ValueError, KeyError, TypeError, NodeError):
          self.client.close()
        time.sleep(backoff)  # a restarting node is not hammered: at most one attempt per PROBE_MAX_S once it has refused twice
        backoff = min(backoff * 2, PROBE_MAX_S)
    finally:
      self._probing = False

  def shadow_frame(self, bufs: Mapping, transforms: dict, inputs: dict) -> None:
    """modeld calls this for every frame the on-device model runs. During the shadow warm-up after an attach the frame also goes
    to the node, so its recurrent state settles on the real road; the answer is only checked, never used. Never raises."""
    if self._shadow_n < 0:
      return
    try:
      job = self._shadow_job
      if job is not None and job.is_alive():  # the node has not answered the last frame yet: this one is not sent, not clean
        self._shadow_clean = 0
        return
      dst_frames = self.small.frames if self.warped else self.frames
      dst_tfm = self.small.npy['tfm'] if self.warped else self.tfm
      self.hazard.before_frame()
      for i, key in enumerate(self.vision_input_names):
        np.copyto(dst_frames[i], np.frombuffer(bufs[key].data, dtype=np.uint8, count=self.geom.size))
        dst_tfm[i] = transforms[key]
      desire = np.where(inputs['desire_pulse'] - self.prev_desire > .99, inputs['desire_pulse'], 0)
      desire[0] = 0
      self.prev_desire[:] = inputs['desire_pulse']
      # copies: the on-device model warps into the same buffers right after this, while the node's answer is awaited
      tensors = {k: np.array(v, copy=True) for k, v in self._frame_tensors().items()}
      job = threading.Thread(target=self._shadow_infer, daemon=True,
                             args=(tensors, desire.astype(np.float32), np.array(inputs['traffic_convention'], dtype=np.float32),
                                   np.array(inputs['action_t'], dtype=np.float32), self._capture_header()))
      self._shadow_job = job
      job.start()
    except Exception as e:  # the on-device model must run this frame whatever happened here
      self._shadow_end(f"shadow frame failed: {type(e).__name__}: {e}", trip=True)

  def _shadow_infer(self, tensors, desire, traffic_convention, action_t, capture_ns) -> None:
    try:
      out, _ = self.client.infer({**tensors, 'desire': desire, 'traffic_convention': traffic_convention, 'action_t': action_t},
                                 deadline_s=self.deadline_s, trim=TRIM_REPLY, capture_ns=capture_ns)
    except (DeadlineExceeded, NodeError) as e:  # slow or refused frame: not clean, the warm-up goes on
      self._shadow_note(False, f"{type(e).__name__}: {e}")
      return
    except Exception as e:  # link lost or corrupted: probe again
      self._shadow_end(f"link: {type(e).__name__}: {e}", trip=False)
      return
    vec = out.get('outputs')
    if vec is None or vec.size != self.n_outputs:
      self._shadow_end(f"node RESULT malformed: outputs {None if vec is None else vec.shape}, contract {self.n_outputs}", trip=True)
      return
    if not np.all(np.isfinite(vec)):
      self._shadow_note(False, "node output not finite")
      return
    code = int(np.asarray(out["integrity"]).reshape(-1)[0]) if "integrity" in out else 0
    self._shadow_note(code == 0, CODE_KIND.get(code, f"code {code}") if code else "")

  def _shadow_note(self, clean: bool, why: str) -> None:
    n = self._shadow_n
    if n < 0:
      return
    n += 1
    if clean:
      self._shadow_clean += 1
    else:
      self._shadow_clean = 0
      cloudlog.warning(f"intel node shadow frame {n}: {why} (result not used)")
    self._shadow_n = n
    if n >= SHADOW_MAX_FRAMES and not self._shadow_settled():
      self._shadow_end(f"not settled after {n} shadow frames", trip=True)

  def _shadow_settled(self) -> bool:
    return self._shadow_n >= SHADOW_MIN_FRAMES and self._shadow_clean >= SHADOW_CLEAN_FRAMES

  def _shadow_end(self, reason: str, trip: bool) -> None:
    """Warm-up abandoned: stay on the on-device model; try_recover probes again (after the cooldown when tripped)."""
    cloudlog.error(f"intel node shadow warm-up ended, on-device model stays: {reason}")
    self._shadow_n = -1
    self.client.close()
    if trip:
      self.governor.trip()

  def _shadow_ready(self) -> bool:
    self._hmi_tick()
    job = self._shadow_job
    if job is not None and job.is_alive():
      return False
    if not self._shadow_settled():
      return False
    n = self._shadow_n
    self._shadow_n, self._shadow_job = -1, None
    self.governor.reset()
    cloudlog.warning(f"intel node attached; switching from the on-device model (warm after {n} shadow frames)")
    self.hmi.attached()
    return True

  def run(self, bufs: Mapping, transforms: dict, inputs: dict, after_enqueue=None):
    """One frame on the node. Any exception is modeld's fallback to the on-device model: its reason and time are kept (G-02) and
    it propagates unchanged."""
    try:
      out = self._run(bufs, transforms, inputs, after_enqueue)
    except Exception as e:
      if self._fault is None:
        now = boot_ns()
        cause = f" ({type(e.__cause__).__name__}: {e.__cause__})" if e.__cause__ is not None else ""
        self._fault = (f"{type(e).__name__}: {e}{cause}"[:240], now, self._first_miss_ns or now)
        self._first_miss_ns = 0
      raise
    if out is None:  # a miss: the episode, if it ends in a fallback, is timed from its first one (D-25 end to end)
      self._first_miss_ns = self._first_miss_ns or boot_ns()
    else:
      self._last_result_ns = boot_ns()
      self._first_miss_ns = 0
    return out

  def note_publish(self, on_node: bool, frame_id: int) -> None:
    """modeld calls this for every modelV2 it fills. The first one from the on-device model after a fallback logs one event
    (G-02: fault -> on-device model in control, from the logs alone); one per fallback, and nothing else is done with it.
    Times are CLOCK_BOOTTIME (the camera's and C++ logMonoTime's clock); publish_mono_ns is CLOCK_MONOTONIC at the same moment, the
    clock of this Python process's modelV2.logMonoTime."""
    fault = self._fault
    if fault is None:
      return
    self._fault = None
    if on_node:  # back on the node before the on-device model published anything
      return
    try:
      now, mono = boot_ns(), time.monotonic_ns()
      reason, t_fault, t_first = fault
      since = round((now - self._last_result_ns) / 1e6, 3) if self._last_result_ns else None
      cap = self._capture_header()
      cloudlog.event("intel_node_fallback_first_small_publish", reason=reason, frame_id=int(frame_id), clock=BOOT_CLOCK,
                     fault_to_small_ms=round((now - t_fault) / 1e6, 3), first_miss_to_small_ms=round((now - t_first) / 1e6, 3),
                     since_last_node_result_ms=since, frame_age_ms=round((now - cap) / 1e6, 3) if cap else None,
                     fault_boot_ns=t_fault, first_miss_boot_ns=t_first, publish_boot_ns=now, publish_mono_ns=mono)
    except Exception:  # a log line must never take modeld down
      pass

  def _run(self, bufs: Mapping, transforms: dict, inputs: dict, after_enqueue=None):
    if not self._warm:
      raise IntelNodeUnavailable("intel node not attached yet")
    now = time.monotonic()
    if now - self._last_stats > 1.0:  # lets the laptop-side monitor see the comma four's view of the link
      self._last_stats = now
      self.client.send_stats(self.client.health(not self.governor.allow_node()))
    self._hmi_tick()
    if not self.governor.allow_node():
      raise self._down("cooldown", "intel node in fallback cooldown")
    # warped mode reuses the small model's frame buffers/transform slots; nv12 mode uses our own
    dst_frames = self.small.frames if self.warped else self.frames
    dst_tfm = self.small.npy['tfm'] if self.warped else self.tfm
    self.hazard.before_frame()  # the detector frame sender discards a copy of the road buffer that races this overwrite
    for i, key in enumerate(self.vision_input_names):
      np.copyto(dst_frames[i], np.frombuffer(bufs[key].data, dtype=np.uint8, count=self.geom.size))
      dst_tfm[i] = transforms[key]
    desire = np.where(inputs['desire_pulse'] - self.prev_desire > .99, inputs['desire_pulse'], 0)
    desire[0] = 0
    self.prev_desire[:] = inputs['desire_pulse']
    try:
      out = self._call(desire, inputs['traffic_convention'], inputs['action_t'])
    except ProtocolError as e:
      # a RESULT that fails its checksum (or a corrupted stream) is handled like a non-finite RESULT: one miss, small model now
      self.governor.record(False)
      self.client.close()
      raise self._down("link_corrupted", f"node link corrupted: {e}") from e
    except (DeadlineExceeded, ConnectionError, OSError, NodeError) as e:
      self.governor.record(False)
      cloudlog.error(f"intel node miss: {e}")
      if not self.governor.allow_node():
        self.client.send_stats(self.client.health(True))
        raise self._down(miss_reason(e), "too many deadline misses") from e  # the miss that tripped it names the cause
      return None  # skip this frame, same as a dropped camera frame
    if after_enqueue is not None:
      after_enqueue()
    vec = out.get('outputs')
    # one frame, one governor entry: a bad RESULT is a miss only, so it cannot reset the consecutive-miss count
    if vec is None or vec.size != self.n_outputs:
      # a RESULT that passed its checksum but is not this contract's output vector (a node of another version or a node bug)
      self.governor.record(False)
      self.client.close()
      raise IntelNodeUnavailable(f"node RESULT malformed: outputs {None if vec is None else vec.shape}, contract {self.n_outputs}")
    if not np.all(np.isfinite(vec)):
      self.governor.record(False)
      raise self._down("invalid_output", "node output not finite")
    if "integrity" in out:
      code = int(np.asarray(out["integrity"]).reshape(-1)[0])
      if code:
        kind = CODE_KIND.get(code, f"code {code}")
        checks = ""
        if "camera_code" in out:      # D-7: the camera checks behind the episode, for the driver alert
          checks = ', '.join(code_names(int(np.asarray(out['camera_code']).reshape(-1)[0]))) or 'unknown'
        self.governor.record(False)
        self.governor.trip()
        self.client.send_stats({**self.client.health(True), "fallback_reason": f"{kind} ({checks})" if checks else kind})
        raise self._down(kind if kind in CODE_KIND.values() else "error",
                         f"node integrity fallback: {kind}" + (f" ({checks})" if checks else ""), checks)
    self.hmi.node_hmi(out.get("driver_hmi"))
    self.governor.record(True)
    parsed = self.parser.parse_outputs({k: vec[np.newaxis, v] for k, v in self.slices.items()})
    self.hazard.after_result(out, dst_frames[0], self.geom, dst_tfm[0], self.frame_ids[0] if self.frame_ids else 0)
    return parsed
