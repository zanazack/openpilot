import contextlib
import json
import math
import random
import time
from unittest import mock

from openpilot.selfdrive.controls.lib import parking_mode as pm

S = 1_000_000_000  # ns


def write(path, t_ns, **kw):
  d = {"seq": 1, "t_ns": t_ns, "engage": True, "hold": True, "direction": 1, "v": 1.0, "curvature": 0.0} | kw
  path.write_text(json.dumps(d))


def angle_of(c):
  return math.degrees(math.atan(c * 3.08)) * 15.2


class TestRequest:
  def test_malformed_requests_are_rejected(self):
    good = {"seq": 1, "t_ns": 5, "engage": True, "hold": False, "direction": -1, "v": 0.5, "curvature": 0.1}
    assert pm.parse_request(json.dumps(good)) is not None
    for bad in ({"engage": 1}, {"hold": "yes"}, {"direction": 0}, {"direction": 1.0}, {"v": -0.1}, {"v": float("nan")},
                {"curvature": float("inf")}, {"seq": True}, {"t_ns": 1.5}):
      assert pm.parse_request(json.dumps(good | bad)) is None, bad
    assert pm.parse_request(json.dumps({k: v for k, v in good.items() if k != "v"})) is None
    assert pm.parse_request("[1, 2]") is None and pm.parse_request("{") is None

  def test_reader_ages_and_refuses_future_or_older_requests(self, tmp_path):
    p = tmp_path / "req.json"
    r = pm.RequestReader(str(p), period=0.)
    assert r.get(10 * S) == (None, math.inf)
    write(p, 10 * S)
    req, age = r.get(10 * S + S // 10)
    assert req is not None and abs(age - 0.1) < 1e-9
    write(p, 9 * S)                       # older than the accepted one
    assert r.get(11 * S)[0].t_ns == 10 * S
    write(p, 20 * S)                      # from the future
    assert r.get(12 * S)[0].t_ns == 10 * S
    p.write_text("garbage")
    assert r.get(13 * S) == (None, math.inf)


def test_drop_events_keeps_static_events():
  class Ev:
    events = [3, 5, 5, 7]
    static_events = [7]
  ev = Ev()
  pm.drop_events(ev, (5, 7))
  assert ev.events == [3, 7]


class TestEngagement:
  def setup_method(self, method):
    self.t = 100 * S

  def eng(self, tmp_path):
    p = tmp_path / "req.json"
    write(p, self.t)
    return pm.ParkingEngagement(pm.RequestReader(str(p), period=0.)), p

  def step(self, e, enabled=False, cruise=False, standstill=True, v=0., gear=1, signal=False, gas=False, torque=0.):
    return e.update(self.t, enabled, cruise, standstill, v, gear, signal, gas, torque)

  def test_engages_on_the_dedicated_signal_at_standstill_in_d_or_r(self, tmp_path):
    for gear in (1, -1):
      e, _ = self.eng(tmp_path)
      assert not self.step(e, gear=gear).engage
      s = self.step(e, gear=gear, signal=True)
      assert s.engage and s.suppress_pcm and s.suppress_reverse == (gear == -1)

  def test_without_the_signal_it_never_engages(self, tmp_path):
    # a brake press and release at a red light, at standstill in D, with a fresh request: not a parking engagement
    e, _ = self.eng(tmp_path)
    for brake_frames in range(3):
      for _ in range(brake_frames):
        assert not self.step(e).engage
      assert not self.step(e, gear=1).engage
    rng = random.Random(1)
    for _ in range(2000):
      kw = dict(enabled=rng.random() < 0.2, cruise=rng.random() < 0.2, standstill=rng.random() < 0.8, v=rng.uniform(0, 3),
                gear=rng.choice((-1, 0, 1)), gas=rng.random() < 0.1, torque=rng.uniform(-3, 3))
      assert not self.step(e, signal=False, **kw).engage, kw

  def test_no_engagement_moving_wrong_gear_stale_gas_or_acc(self, tmp_path):
    cases = [dict(standstill=False, v=0.5), dict(gear=0), dict(gas=True), dict(cruise=True), dict(enabled=True)]
    for kw in cases:
      e, _ = self.eng(tmp_path)
      assert not self.step(e, signal=True, **kw).engage, kw
    e, p = self.eng(tmp_path)
    self.t += int(pm.HOLD_TIMEOUT * S) + 1
    assert not self.step(e, signal=True).engage

  def test_disengages_on_every_exit_condition(self, tmp_path):
    exits = [dict(v=pm.V_EXIT + 0.01, standstill=False), dict(gear=0), dict(gear=-1, standstill=False, v=0.3), dict(gas=True),
             dict(cruise=True), dict(torque=pm.DRIVER_TORQUE_EXIT + 0.1), dict(torque=-pm.DRIVER_TORQUE_EXIT - 0.1)]
    for kw in exits:
      e, _ = self.eng(tmp_path)
      assert self.step(e, signal=True).engage
      s = self.step(e, enabled=True, **kw)
      assert s.cancel and s.reason and not e.active, kw
    e, p = self.eng(tmp_path)
    self.step(e, signal=True)
    write(p, self.t, engage=False)
    assert self.step(e, enabled=True).cancel
    e, p = self.eng(tmp_path)
    self.step(e, signal=True)
    self.t += int(pm.EXIT_TIMEOUT * S) + 1
    assert self.step(e, enabled=True).cancel

  def test_no_reengagement_until_the_request_is_withdrawn(self, tmp_path):
    e, p = self.eng(tmp_path)
    assert self.step(e, signal=True).engage
    self.step(e, enabled=False)             # a brake press ended it (pedalPressed in selfdrived)
    assert not self.step(e, signal=True).engage
    write(p, self.t, engage=False)
    self.step(e)
    write(p, self.t, engage=True)
    assert self.step(e, signal=True).engage

  def test_gear_change_at_standstill_keeps_parking(self, tmp_path):
    e, _ = self.eng(tmp_path)
    self.step(e, signal=True)
    s = self.step(e, enabled=True, gear=-1)
    assert not s.cancel and s.suppress_reverse and e.active


class TestController:
  def ctl(self, tmp_path, t, **kw):
    p = tmp_path / "req.json"
    write(p, t, **kw)
    return pm.ParkingController(pm.RequestReader(str(p), period=0.))

  def run(self, c, t, v=0.5, standstill=False, gear=1, engaged=True, angle=0., rate=0.):
    return c.update(t, engaged, v, standstill, gear, angle, rate, 0., angle_of)

  def test_hold_to_run_release_stops_and_holds(self, tmp_path):
    c = self.ctl(tmp_path, S, hold=False)
    s = self.run(c, S)
    assert s.active and not s.moving_allowed and s.accel == pm.ACCEL_STOP
    assert self.run(c, S, v=0., standstill=True).accel == pm.ACCEL_STANDSTILL

  def test_stale_request_direction_mismatch_and_overspeed_hold(self, tmp_path):
    c = self.ctl(tmp_path, S)
    assert self.run(c, S + int(pm.HOLD_TIMEOUT * S) + 1).hold_reason == "request stale"
    assert self.run(self.ctl(tmp_path, S, direction=-1), S).hold_reason == "gear does not match the leg"
    assert self.run(self.ctl(tmp_path, S), S, v=pm.V_CAP + 0.01).hold_reason == "speed above cap"

  def test_engaged_without_a_valid_request_stops_with_no_steering(self, tmp_path):
    c = self.ctl(tmp_path, S)
    assert self.run(c, S).active
    write(tmp_path / "req.json", S + S // 10, engage=False)
    s = self.run(c, S + S // 10)
    assert s.active and not s.lat_active and s.accel == pm.ACCEL_STOP and s.torque == 0.
    s = self.run(self.ctl(tmp_path, S), S, gear=0)
    assert s.active and not s.lat_active

  def test_never_acts_without_a_recent_engage_request(self, tmp_path):
    # enabled without stock ACC for a frame (an ACC drop) is not parking unless a requester asked for it within EXIT_TIMEOUT
    assert not self.run(pm.ParkingController(pm.RequestReader(str(tmp_path / "missing.json"), period=0.)), S).active
    assert not self.run(self.ctl(tmp_path, S, engage=False), S).active
    c = self.ctl(tmp_path, S)
    assert self.run(c, S).active
    assert not self.run(c, S + int(2 * pm.EXIT_TIMEOUT * S) + 1).active

  def test_not_engaged_or_above_exit_speed_does_nothing(self, tmp_path):
    c = self.ctl(tmp_path, S)
    assert not self.run(c, S, engaged=False).active
    assert not self.run(c, S, v=pm.V_EXIT + 0.01).active

  def test_limits_hold_for_any_request(self):
    rng = random.Random(0)
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
      p = Path(d) / "req.json"
      c = pm.ParkingController(pm.RequestReader(str(p), period=0.))
      t, last = S, 0.
      for _ in range(3000):
        write(p, t, hold=rng.random() < 0.8, direction=rng.choice((1, -1)), v=rng.uniform(0, 10), curvature=rng.uniform(-1, 1))
        s = c.update(t, True, rng.uniform(0, pm.V_EXIT), rng.random() < 0.1, rng.choice((1, -1)), rng.uniform(-500, 500),
                     rng.uniform(-300, 300), 0., angle_of)
        assert s.active and pm.ACCEL_MIN <= s.accel <= pm.ACCEL_MAX and -1. <= s.torque <= 1.
        assert abs(s.curvature) <= pm.MAX_CURVATURE + 1e-12
        assert abs(s.curvature - last) <= pm.MAX_CURVATURE_RATE * pm.DT_CTRL + 1e-12
        last, t = s.curvature, t + S // 100


@contextlib.contextmanager
def no_fs_calls():
  def boom(*a, **k):
    raise AssertionError("filesystem call on the control thread")
  with mock.patch("builtins.open", boom), mock.patch("io.open", boom), mock.patch("os.open", boom), mock.patch("os.stat", boom):
    yield


def wait_for(cond, timeout=2.):
  end = time.monotonic() + timeout
  while not cond() and time.monotonic() < end:
    time.sleep(0.005)
  assert cond()


class TestNoFileIO:
  def fake_reads(self, monkeypatch):
    reads = []

    def fake(path):
      reads.append(path)
      return pm.ParkingRequest(1, time.monotonic_ns(), True, True, 1, 1.0, 0.)
    monkeypatch.setattr(pm, "read_request_file", fake)
    return reads

  def update_controller(self, c, engaged, v):
    return c.update(time.monotonic_ns(), engaged, v, v < 0.01, 1, 0., 0., 0., angle_of)

  def update_engagement(self, e, enabled, standstill, v):
    return e.update(time.monotonic_ns(), enabled, False, standstill, v, 1, False, False)

  def test_idle_at_highway_speed_does_no_file_calls_and_the_thread_reads_nothing(self, monkeypatch):
    reads = self.fake_reads(monkeypatch)
    c, e = pm.ParkingController(), pm.ParkingEngagement()
    with no_fs_calls():
      for _ in range(20):
        assert not self.update_controller(c, False, 30.).active
        assert not self.update_controller(c, True, 30.).active
        assert not self.update_engagement(e, True, False, 30.).engage
        time.sleep(0.01)
    assert reads == []

  def test_engaged_does_no_file_calls_on_the_control_thread(self, monkeypatch):
    reads = self.fake_reads(monkeypatch)
    c, e = pm.ParkingController(), pm.ParkingEngagement()
    self.update_controller(c, True, 0.5)
    self.update_engagement(e, False, True, 0.)
    wait_for(lambda: len(reads) >= 2)
    with no_fs_calls():
      for _ in range(20):
        assert self.update_controller(c, True, 0.5).active
        self.update_engagement(e, False, True, 0.)
        time.sleep(0.01)
    c.reader.set_armed(False)
    e.reader.set_armed(False)

  def test_oversized_request_is_rejected(self, tmp_path):
    p = tmp_path / "req.json"
    base = json.dumps({"seq": 1, "t_ns": 5, "engage": True, "hold": True, "direction": 1, "v": 1.0, "curvature": 0.0})
    p.write_text(base.ljust(pm.MAX_REQUEST_BYTES))
    assert pm.read_request_file(str(p)) is not None
    p.write_text(base.ljust(pm.MAX_REQUEST_BYTES + 1))
    assert pm.read_request_file(str(p)) is None
    assert pm.read_request_file(str(tmp_path)) is None    # not a regular file
    assert pm.read_request_file(str(tmp_path / "missing.json")) is None

  def test_disarmed_thread_does_no_reads(self, monkeypatch):
    reads = self.fake_reads(monkeypatch)
    r = pm.RequestReader("/nonexistent", period=0.01)
    time.sleep(0.1)
    assert reads == [] and r.get(time.monotonic_ns()) == (None, math.inf)
    r.set_armed(True)
    wait_for(lambda: len(reads) >= 2)
    wait_for(lambda: r.get(time.monotonic_ns())[0] is not None)
    r.set_armed(False)
    time.sleep(0.05)
    n = len(reads)
    time.sleep(0.1)
    assert len(reads) == n
