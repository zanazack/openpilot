#!/usr/bin/env python3
"""Shadow warm-up after an intel node attach (intel_remote.py). Plain asserts, no pytest needed.
  PYTHONPATH=/data/openpilot python3 test_intel_shadow.py [path/to/intel_remote.py]"""
import importlib.util
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "intel_remote.py")
spec = importlib.util.spec_from_file_location("intel_remote_under_test", SRC)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
N, G = 16, 64
CODE = next(iter(mod.CODE_KIND))
DEFAULTS = (mod.SHADOW_MIN_FRAMES, mod.SHADOW_CLEAN_FRAMES, mod.SHADOW_MAX_FRAMES)


class Client:
  def __init__(s):
    s.contract, s.addr = {}, ("192.168.77.2", 5599)
    s.resets = s.closed = 0
    s.script, s.sent = [], []

  def reset_state(s): s.resets += 1
  def close(s): s.closed += 1

  def infer(s, tensors, deadline_s, trim, capture_ns):
    s.sent.append(tensors)
    k = s.script.pop(0) if s.script else "ok"
    if k == "late":
      raise mod.DeadlineExceeded("late")
    if k == "drop":
      raise ConnectionError("peer closed connection")
    vec = np.full(N, np.nan if k == "nan" else 0.0, np.float32)
    return {"outputs": vec, "integrity": np.array([CODE if k == "code" else 0])}, None


class Gov:
  def __init__(s): s.trips = s.resets = 0
  def trip(s): s.trips += 1
  def reset(s): s.resets += 1
  def cooldown_remaining_s(s): return 0.0
  def allow_node(s): return True


class Hmi:
  def __init__(s): s.attached_n, s.fallbacks = 0, []
  def attached(s): s.attached_n += 1
  def fallback(s, *a): s.fallbacks.append(a)
  def flush(s): pass
  def take_answer(s): return None


WARP = np.zeros((2, 6, 128, 256), np.uint8)


def make():
  o = object.__new__(mod.IntelRemoteModelState)
  small = SimpleNamespace(frames=[np.zeros(G, np.uint8), np.zeros(G, np.uint8)], npy={"tfm": np.zeros((2, 3, 3), np.float32)},
                          copy_inputs=lambda: None, warp_inputs={}, run_warp=lambda: SimpleNamespace(numpy=lambda: WARP))
  o.__dict__.update(client=Client(), governor=Gov(), hmi=Hmi(), hazard=SimpleNamespace(before_frame=lambda: None),
                    link=SimpleNamespace(fallback=lambda: None, attached=lambda: None), small=small, warped=True,
                    geom=SimpleNamespace(size=G), vision_input_names=["a", "b"], prev_desire=np.zeros(8, np.float32),
                    n_outputs=N, deadline_s=0.04, frame_ids=(1, 1), capture_ns=0, _recovered=threading.Event(),
                    _probing=True, geom_problem="", _warm=True, _t0=time.monotonic(), _link_reason="",
                    _next_answer_poll=float("inf"))
  o._recovered.set()
  return o


BUFS = {"a": SimpleNamespace(data=bytes(G)), "b": SimpleNamespace(data=bytes(G))}
TF = {"a": np.eye(3), "b": np.eye(3)}
INP = {"desire_pulse": np.zeros(8, np.float32), "traffic_convention": np.zeros(2, np.float32), "action_t": np.zeros(2, np.float32)}


def frame(o):
  """modeld's order: try_recover, then (still on the on-device model) shadow_frame, then the on-device model runs."""
  if o.try_recover():
    return True
  o.shadow_frame(BUFS, TF, INP)
  if o._shadow_job is not None:
    o._shadow_job.join()
  return False


def run_until_switch(o, limit=400):
  for k in range(limit):
    if frame(o):
      return k
  return None


def t_clean_attach_switches_after_min_frames():
  o = make()
  assert not frame(o), "the attach frame itself must not switch"
  assert o.client.resets == 1 and o.hmi.attached_n == 0
  run_until_switch(o)
  assert len(o.client.sent) == mod.SHADOW_MIN_FRAMES, len(o.client.sent)
  assert o.client.resets == 1, "no second reset: the warm state is the one used"
  assert o.hmi.attached_n == 1 and o.governor.trips == 0 and o._shadow_n == -1


def t_shadow_output_never_published_and_no_alert():
  o = make()
  frame(o)
  for _ in range(mod.SHADOW_MIN_FRAMES - 1):
    assert not frame(o)
  assert o.hmi.attached_n == 0 and o.hmi.fallbacks == []


def t_integrity_code_in_warmup_does_not_trip_and_delays_switch():
  o = make()
  o.client.script = ["ok"] * (mod.SHADOW_MIN_FRAMES - 6) + ["code"]  # the code lands 5 frames before the minimum
  run_until_switch(o)
  assert o.governor.trips == 0
  assert len(o.client.sent) == (mod.SHADOW_MIN_FRAMES - 5) + mod.SHADOW_CLEAN_FRAMES, len(o.client.sent)


def t_default_min_covers_the_node_monitor_warmup():
    """Every clean frame the switch counts comes after the node's OutputMonitor armed its plan checks (61st / 62nd frame)."""
    if mod.os.getenv("INTEL_NODE_SHADOW_FRAMES") is None:
        assert DEFAULTS[0] == mod.NODE_MONITOR_WARMUP + 1 + mod.SHADOW_CLEAN_FRAMES == 71, DEFAULTS


def t_never_settles_ends_with_trip_and_close():
  o = make()
  o.client.script = ["code"] * 1000
  assert run_until_switch(o, mod.SHADOW_MAX_FRAMES + 20) is None
  assert len(o.client.sent) == mod.SHADOW_MAX_FRAMES
  assert o.governor.trips == 1 and o.client.closed == 1 and o.hmi.attached_n == 0 and o._shadow_n == -1


def t_link_drop_ends_without_trip():
  o = make()
  o.client.script = ["ok"] * 5 + ["drop"]
  assert run_until_switch(o, 50) is None
  assert o.client.closed == 1 and o.governor.trips == 0 and o._shadow_n == -1


def t_late_and_nan_are_not_clean_but_continue():
  o = make()
  o.client.script = ["ok"] * (mod.SHADOW_MIN_FRAMES - 10) + ["late"] * 3 + ["nan"] * 3  # last bad frame 4 before the minimum
  run_until_switch(o)
  assert o.governor.trips == 0 and len(o.client.sent) == (mod.SHADOW_MIN_FRAMES - 4) + mod.SHADOW_CLEAN_FRAMES


def t_busy_node_frame_not_sent_and_not_clean():
  o = make()
  frame(o)
  o._shadow_clean = 7
  gate = threading.Event()
  o._shadow_job = threading.Thread(target=gate.wait, daemon=True)
  o._shadow_job.start()
  sent = len(o.client.sent)
  o.shadow_frame(BUFS, TF, INP)
  assert len(o.client.sent) == sent and o._shadow_clean == 0
  assert not o.try_recover(), "never switch while an answer is still out"
  gate.set()
  o._shadow_job.join()


def t_sent_image_is_a_copy_of_the_warp_buffer():
  o = make()
  frame(o)
  WARP[:] = 0
  frame(o)
  WARP[:] = 9
  assert int(o.client.sent[-1]["new_img"].max()) == 0
  WARP[:] = 0


def t_zero_frames_restores_immediate_switch():
  mod.SHADOW_MIN_FRAMES = 0
  try:
    o = make()
    assert o.try_recover() and o.hmi.attached_n == 1 and o.client.resets == 1
  finally:
    mod.SHADOW_MIN_FRAMES = DEFAULTS[0]


def t_not_warming_shadow_frame_is_a_noop():
  o = make()
  o._recovered.clear()
  o.shadow_frame(BUFS, TF, INP)
  assert o.client.sent == [] and o._shadow_job is None


def t_desire_edge_carried_into_the_switch():
  o = make()
  frame(o)
  INP["desire_pulse"][3] = 1.0
  try:
    run_until_switch(o)
    assert o.prev_desire[3] == 1.0, "no fresh pulse at the switch: the node already saw it"
  finally:
    INP["desire_pulse"][3] = 0.0


if __name__ == "__main__":
  tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("t_")]
  fails = 0
  for name, fn in tests:
    try:
      fn()
      print("PASS", name)
    except Exception as e:
      fails += 1
      print("FAIL", name, type(e).__name__, e)
  print(f"{len(tests) - fails} passed, {fails} failed")
  sys.exit(1 if fails else 0)
