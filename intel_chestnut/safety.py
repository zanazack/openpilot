"""Silent-failure detection on the node's output stream.

A driving model can fail without crashing: a camera freezes and the model keeps "driving" on a stale picture, the output
sticks, the recurrent state drifts or blows up, or the plan teleports between frames. None of those make the output
non-finite, so each is checked here every frame, in well under a millisecond, with no thresholds that need driving data:

* ``frozen_camera``  the warped input frame is bit-identical for ``freeze_frames`` consecutive frames. When the comma four sends its
                     camera frame id (``frame_id``, negotiated in HELLO), a repeat only counts if the frame id moved on: the same bytes
                     under the same id are one frame sent twice, not a frozen camera (the node refuses those before the model runs)
* ``frozen_output``  the plan is bit-identical for ``freeze_frames`` frames while the input changed (stuck node/device)
* ``plan_jump``      frame-to-frame plan change (in units of the model's own predicted plan std) is a robust outlier versus its own
                     recent history (median/MAD over the changes of the last ``JUMP_WINDOW`` frames, so the score does not depend on
                     when the monitor attached); while the plan's own speed is under ``JUMP_SLOW_SPEED``, on ``JUMP_LOW_SPEED_FRAMES`` /
                     ``JUMP_SLOW_FRAMES`` frames in a row (a slow car's plan switches mode in one frame)
* ``state_drift``    the recurrent hidden-state norm is an outlier versus its own recent history, or above ``STATE_NORM_MAX``
* ``range``          any output magnitude is implausibly large (corruption that is still finite)
* ``plan_backward``  after warmup, the plan's forward position or forward speed is negative by more than ``BACKWARD_STD`` of
                     its own predicted std, or (stopped) any forward speed below -``STANDSTILL_BACK_V`` m/s, for ``freeze_frames``
                     frames in a row (a sign-flipped or drifting plan)
* ``plan_anchor``    the plan's position at t=0 is more than ``ANCHOR_LIMIT_M`` from the car (a teleport, a drift, a misaligned output)

A finding is emitted only after that condition is already confirmed (persistence count, or a robust score past
``z_limit`` after warmup, or a magnitude past ``RANGE_LIMIT``, ``STATE_NORM_MAX`` or ``ANCHOR_LIMIT_M``). The server attaches an ``integrity`` code to that
frame. The comma four treats it like a non-finite RESULT: it raises, returns to the small model already loaded in
modeld, and stays there for the governor cooldown. The event log is still rate-limited so a persistent fault does
not flood it. The node adds one code of its own through the same path, ``camera_degraded`` (camhealth.py's confirmed episode).
Radar and chassis cross-checks are a different class (a second opinion, not a corrupt node) and stay observe-only in their own
modules.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

DEFAULT_SLICES = {"plan": [917, 1907], "hidden_state": [2066, 18450]}
RANGE_LIMIT = 1e5
PLAN_SD_CLIP = (0.05, 50.0)   # predicted plan std used to scale the plan change; a garbage log-std can neither zero nor explode the score
# chestnut plan: 33 horizon points x (position, velocity, acceleration, orientation, orientation rate) x (x, y, z), means then log-stds.
# plan_backward only runs on that layout (column 0 = forward position, column 3 = forward speed).
PLAN_SHAPE = (33, 15)
HIDDEN_SIZE = 16384           # chestnut's recurrent state: STATE_NORM_MAX only applies to it
# On 27 real segments (1.7 h, scripts/plan_jump_eval.py) every backward plan was in the first ~30 frames after a state reset; after the
# 60-frame warmup the worst value held for 4 frames was 3.44 (margin 1.45x); on 31 segments, held for 2 frames, 4.03 (1.24x).
BACKWARD_STD = 5.0
# Round 8 (docs/VALIDATION.md; limits from the 17 calibration segments, judged on the 14 test segments).
# The plan is anchored at the car: its position at t=0 is 0.0 on every frame of 31 real segments (warmup included) and within 2e-8 m in
# the true FP32 reference (7,800 frames). A plan whose origin moved (a teleport, a drift, a misaligned output) is corrupt on its first frame.
ANCHOR_LIMIT_M = 0.01
# While the plan's own speed at t=0 is under STANDSTILL_V, a forward speed below -STANDSTILL_BACK_V (m/s) anywhere on the horizon is backward
# (calibration worst 0.136 m/s, test 0.103); BACKWARD_STD alone cannot see a negated stopped plan, whose stds are as large as its speeds.
# Decision D-34 (2026-12-04): 0.25 m/s (was 0.5), margin 1.8x over the clean worst.
STANDSTILL_V = 0.5
STANDSTILL_BACK_V = 0.25
# Hidden-state norm ceiling: 2x the calibration maximum (5,744; test maximum 5,900). A slow blow-up that the robust baseline's regime rule
# would absorb still crosses it.
STATE_NORM_MAX = 11500.0
# Below JUMP_LOW_SPEED (m/s, the plan's own speed now and on the previous frame) plan_jump needs JUMP_LOW_SPEED_FRAMES outlier frames in a
# row: a stopped car's plan switches between "stay" and "go" in one frame and holds the new mode (7 of the 8 false fallbacks on real
# video, up to 106 robust sigma; the calibration segments have no single-frame z over 3.4 between 0.5 and 3 m/s). Garbage changes every frame.
JUMP_LOW_SPEED = STANDSTILL_V
JUMP_LOW_SPEED_FRAMES = 3
# Decision D-42 (2026-12-04; docs/REQUIREMENTS.md, VALIDATION.md): every false trigger of the scenario tests was plan_jump under 7 m/s.
# From JUMP_LOW_SPEED up to JUMP_SLOW_SPEED, 2 outlier frames in a row as well: on clean video 61 % of the outlier runs in that band are one
# frame, and 3 frames would exceed D-1a's 2 and lose stopped garbage. The baseline is every plan change of the last JUMP_WINDOW frames
# (``_History``): a function of the plan history only, not of the frame the monitor attached on. Under JUMP_SLOW_SPEED it scores against the
# whole window (a stop's tiny changes do not make the pull-away's re-plan a fault); from it on, against the part under 6 robust sigma, the
# tail ``_Robust`` keeps out of its ring (garbage at highway speed stays as visible as before).
# When the comma four's camera frame id skips by one frame (an isolated dropped frame: D-42's in-spec camera drops are <= 1 %, isolated),
# the plan change spans 2 frame periods: plan_jump scores the change per period (/ 2) and records it once per period, so the window still
# spans JUMP_WINDOW periods. A longer gap is out of the specification and keeps the plain frame-to-frame score.
JUMP_SLOW_SPEED = 7.0
JUMP_SLOW_FRAMES = 2
JUMP_WINDOW = 300
JUMP_GAP_PERIODS = 2
# Decision D-44 (2026-12-05): near standstill (the plan's own speed under JUMP_LOW_SPEED) plan_jump needs JUMP_LOW_SPEED_FRAMES = 3 outlier
# frames in a row (D-1a's 2 elsewhere; an approved exception for near standstill only): a stopped car's "stay" -> "go" switch takes 2 frames.
# Not applied, failed the gate: excluding the plan change across a re-attach gap (docs/REQUIREMENTS.md D-44).
# Decision D-47 (2026-12-05): under JUMP_SLOW_SPEED an outlier frame whose change is rough along the horizon (``plan_roughness`` >=
# JUMP_ROUGH_LIMIT) confirms plan_jump on that frame: the persistence above exists for a model re-plan, which is smooth along the horizon
# (every clean frame with z > 20 under 7 m/s on the 842 public dumps is <= 0.27), not for noise (white noise is about 2.4). Smooth changes
# keep JUMP_LOW_SPEED_FRAMES / JUMP_SLOW_FRAMES.
JUMP_ROUGH_LIMIT = 1.0
PLAN_N_T, PLAN_W = 33, 15     # the chestnut plan head: 33 horizon points x 15 values (means), then the same for log-stds
FREEZE_SAMPLE_STRIDE = 61    # frozen_camera compares every 61st byte first (6.4 k of the 393 KB warped frame), then all bytes if those match

# Confirmed faults that drop the big-model plan. Order is the on-wire code (1-based) in the ``integrity`` tensor.
# Nothing in this list is log-only: a stuck plan, hidden-state drift and an absurd magnitude are the same class of
# silent failure as a frozen image or a jumped plan. One noisy frame does not qualify. ``frozen_*`` wait for
# ``freeze_frames``. ``plan_jump`` and ``state_drift`` wait until warmup and then require z > ``z_limit`` (default
# 20 robust sigma; samples under 6 sigma are absorbed into the baseline). ``range`` has no persistence count
# because it is the finite twin of a non-finite output: one sample past ``RANGE_LIMIT`` is already corruption.
# ``plan_backward`` waits for warmup and then ``freeze_frames`` frames in a row. ``camera_degraded`` is not an OutputMonitor finding:
# the node sets it while camhealth's debounced "camera degraded" episode is confirmed in the current session (decision D-7).
# ``plan_anchor`` (round 8) is ``range``'s kind: a physical invariant broken by far more than the clean data ever does, so one frame.
# New kinds are appended: codes never move.
FALLBACK_KINDS = ("frozen_camera", "frozen_output", "plan_jump", "state_drift", "range", "plan_backward", "camera_degraded",
                  "plan_anchor")
# Persistence of frozen_camera, frozen_output and plan_backward (decision D-1a, 2026-12-03: 2 frames, ~50 ms at 20 Hz; was 4).
FREEZE_FRAMES = 2
INTEGRITY_CODE = {kind: i + 1 for i, kind in enumerate(FALLBACK_KINDS)}
CODE_KIND = {code: kind for kind, code in INTEGRITY_CODE.items()}


def fallback_kind(findings: list["Finding"]) -> str | None:
    """First confirmed silent failure in ``findings``, or None. Rate-limiting is the caller's concern."""
    for f in findings:
        if f.kind in INTEGRITY_CODE:
            return f.kind
    return None


def integrity_code(findings: list["Finding"]) -> int:
    kind = fallback_kind(findings)
    return 0 if kind is None else INTEGRITY_CODE[kind]


@dataclass
class Finding:
    kind: str
    detail: str
    severity: str = "warn"


class _Robust:
    """Rolling median/MAD outlier score for a positive scalar series.

    Outliers do not move the baseline, but a *sustained* shift (``regime_frames`` in a row) is a new regime, not a
    glitch: the baseline is rebuilt, so e.g. the hidden state settling after a reset does not alarm forever."""

    def __init__(self, n: int = 300, warmup: int = 60, regime_frames: int = 40):
        self._ring = np.empty(n, dtype=np.float64)   # the last n accepted samples, in no particular order (medians do not care)
        self._len = self._pos = 0
        self._nan = False
        self.warmup = warmup
        self.regime_frames = regime_frames
        self.streak = 0

    @property
    def buf(self) -> np.ndarray:
        """The baseline samples (a view; order is not meaningful)."""
        return self._ring[:self._len]

    def clear(self) -> None:
        self._len = self._pos = 0
        self._nan = False
        self.streak = 0

    def _append(self, x: float) -> None:
        self._ring[self._pos] = x
        self._pos = (self._pos + 1) % self._ring.size
        self._len = min(self._len + 1, self._ring.size)
        self._nan |= x != x

    def _median(self, a: np.ndarray) -> float:
        """``np.median`` of a 1-D float64 array (the same order statistics, the same mean of the middle two), without its per-call
        overhead. A NaN in the baseline goes through ``np.median`` itself so that case stays identical too."""
        if self._nan:
            return float(np.median(a))
        h = a.size // 2
        if a.size % 2:
            return float(np.partition(a, h)[h])
        p = np.partition(a, (h - 1, h))
        return float((p[h - 1] + p[h]) / 2)

    def score(self, x: float) -> float:
        if self._len < self.warmup:
            self._append(x)
            return 0.0
        a = self.buf
        med = self._median(a)
        mad = self._median(np.abs(a - med)) * 1.4826 + 1e-9 + 0.02 * abs(med)  # floor: avoid hair-trigger on flat series
        z = (x - med) / mad
        if z < 6.0:
            self.streak = 0
            self._append(x)
            return z
        self.streak += 1
        if self.streak >= self.regime_frames:
            self.clear()
            self._append(x)
            return 0.0
        return z


class _History(_Robust):
    """plan_jump's baseline: the samples of the last ``n`` frame periods, every one of them (no acceptance gate, no regime rebuild), so the
    score is a function of the series' last ``n`` periods alone. ``periods`` (set per sample by the caller): the sample spans that many
    frame periods (camera frames not delivered); it is recorded once per period. ``trim`` (set per sample by the caller): score against the
    window's samples under 6 robust sigma of the window itself."""

    trim = False
    periods = 1

    def _scale(self, a: np.ndarray) -> tuple[float, float]:
        med = self._median(a)
        return med, self._median(np.abs(a - med)) * 1.4826 + 1e-9 + 0.02 * abs(med)

    def score(self, x: float) -> float:
        n = max(1, min(int(self.periods), self._ring.size))
        if self._len < self.warmup:
            for _ in range(n):
                self._append(x)
            return 0.0
        a = self.buf
        med, mad = self._scale(a)
        if self.trim:
            kept = a[a < med + 6.0 * mad]
            if kept.size:
                med, mad = self._scale(kept)
        for _ in range(n):
            self._append(x)
        return (x - med) / mad


def plan_roughness(plan: np.ndarray, prev: np.ndarray) -> float:
    """How rough the frame-to-frame plan change is along the 33-point horizon (D-47): the norm of its second difference over the horizon
    divided by its norm, on the change plan_jump scores (means in units of the previous frame's predicted std, plus the log-std change).
    Scale-free: a model re-plan is smooth along the horizon, white noise is about sqrt(6)."""
    n = PLAN_N_T * PLAN_W
    p, q = plan.astype(np.float64), prev.astype(np.float64)
    sd = np.clip(np.exp(np.clip(q[n:], -20.0, 20.0)), *PLAN_SD_CLIP)
    d = np.concatenate([((p[:n] - q[:n]) / sd).reshape(PLAN_N_T, PLAN_W), (p[n:] - q[n:]).reshape(PLAN_N_T, PLAN_W)], axis=1)
    d2 = d[2:] - 2.0 * d[1:-1] + d[:-2]
    return float(np.linalg.norm(d2) / (np.linalg.norm(d) + 1e-12))


class OutputMonitor:
    backward_std = BACKWARD_STD
    anchor_limit = ANCHOR_LIMIT_M
    standstill_back_v = STANDSTILL_BACK_V
    state_norm_max = STATE_NORM_MAX
    jump_low_speed = JUMP_LOW_SPEED
    jump_slow_speed = JUMP_SLOW_SPEED
    jump_slow_frames = JUMP_SLOW_FRAMES
    jump_low_frames = JUMP_LOW_SPEED_FRAMES
    jump_rough_limit = JUMP_ROUGH_LIMIT
    jump_baseline = _History

    def __init__(self, slices: dict | None = None, freeze_frames: int = FREEZE_FRAMES, z_limit: float = 20.0,
                 min_interval_s: float = 2.0, backward_frames: int | None = None):
        s = {**DEFAULT_SLICES, **(slices or {})}
        self.plan = slice(*s["plan"])
        self.hidden = slice(*s["hidden_state"])
        self.freeze_frames = freeze_frames
        self.backward_frames = freeze_frames if backward_frames is None else backward_frames   # shipped: the same persistence
        self.z_limit = z_limit
        self.min_interval_s = min_interval_s
        self._prev_plan: np.ndarray | None = None
        self._prev_img: np.ndarray | None = None    # the previous input frame's bytes (flat uint8 copy)
        self._prev_frame_id: tuple | None = None
        self._same_img = 0
        self._same_plan = 0
        self._jump = self.jump_baseline(n=JUMP_WINDOW)
        self._drift = _Robust()
        self._frames = 0      # since the last reset: the model plans backward while its state settles
        self._back = 0
        self._jumps = 0       # plan_jump outlier frames in a row
        self._rough = 0.0     # plan_roughness of the last scored change (D-47)
        self._last_emit: dict[str, float] = {}
        self.counts: dict[str, int] = {}

    def reset(self) -> None:
        """New session (recurrent state reset): forget frame-to-frame history, keep the learned baselines."""
        self._prev_plan = None
        self._prev_img = None
        self._prev_frame_id = None
        self._same_img = self._same_plan = 0
        self._frames = self._back = self._jumps = 0
        self._drift.clear()  # the hidden state restarts from zero and re-settles

    def _emit(self, out: list[Finding], f: Finding, now: float) -> None:
        self.counts[f.kind] = self.counts.get(f.kind, 0) + 1
        if now - self._last_emit.get(f.kind, -1e9) >= self.min_interval_s:
            self._last_emit[f.kind] = now
            out.append(f)

    def _same_frame(self, img: np.ndarray) -> bool:
        """True iff ``img``'s bytes equal the previous frame's, byte for byte, and remembers ``img``.

        A strided sample is compared first: a live camera changes bytes all over the frame, so a changed frame almost always differs
        there and costs one copy into the kept buffer. Only when the sample matches are all bytes compared (no hash: a changed frame
        can never collide with the previous one)."""
        b = np.ascontiguousarray(img).reshape(-1).view(np.uint8)
        prev = self._prev_img
        if prev is None or prev.size != b.size:
            self._prev_img = b.copy()
            return False
        if np.array_equal(b[::FREEZE_SAMPLE_STRIDE], prev[::FREEZE_SAMPLE_STRIDE]) and np.array_equal(b, prev):
            return True
        np.copyto(prev, b)
        return False

    def _plan_delta(self, plan: np.ndarray, prev: np.ndarray) -> float:
        """Frame-to-frame plan change that ``plan_jump`` scores. The plan is an MDN head (means, then log-stds): the change of the means is
        measured in units of the previous frame's own predicted std (clipped to PLAN_SD_CLIP), plus the raw change of the log-stds.

        On 27 min of real driving video the raw L2 change raised 12 false fallbacks, all at standstill or in low-speed turns where the
        model is unsure anyway; this score raised 8 (a subset) and detects every injected fault class equally well or better
        (scripts/plan_jump_eval.py, docs/VALIDATION.md)."""
        n = plan.size // 2
        p, q = plan.astype(np.float64), prev.astype(np.float64)
        sd = np.clip(np.exp(np.clip(q[n:], -20.0, 20.0)), *PLAN_SD_CLIP)
        self._rough = plan_roughness(plan, prev) if plan.size == 2 * PLAN_N_T * PLAN_W else 0.0
        return float(np.sqrt(np.sum(((p[:n] - q[:n]) / sd) ** 2) + np.sum((p[n:] - q[n:]) ** 2)))

    @staticmethod
    def _plan_speed(plan: np.ndarray, prev: np.ndarray) -> float:
        """The chestnut plan's own forward speed at t=0, the larger of now and the previous frame."""
        return max(abs(float(plan[3])), abs(float(prev[3])))

    def _jump_frames(self, plan: np.ndarray, prev: np.ndarray, chestnut: bool) -> int:
        """Outlier frames in a row that confirm ``plan_jump`` at the plan's own speed (now and on the previous frame)."""
        if not chestnut:
            return 1
        v = self._plan_speed(plan, prev)
        frames = self.jump_low_frames if v < self.jump_low_speed else (self.jump_slow_frames if v < self.jump_slow_speed else 1)
        if frames > 1 and self._rough >= self.jump_rough_limit:
            return 1
        return frames

    @staticmethod
    def _backward(plan: np.ndarray) -> float:
        """How far backward the plan goes, in units of its own predicted std: the max over the horizon of -x / sd_x and -v_x / sd_vx.

        A frame-to-frame score sees a persistent sign flip only on its first frame, and at standstill that one change is within the
        model's normal re-planning; this is checked on every frame. Same std clip as ``_plan_delta``."""
        n = plan.size // 2
        mu = plan[:n].reshape(PLAN_SHAPE)[:, 0:4:3].astype(np.float64)   # columns 0 and 3 only: 66 of the 990 values
        sd = np.clip(np.exp(np.clip(plan[n:].reshape(PLAN_SHAPE)[:, 0:4:3].astype(np.float64), -20.0, 20.0)), *PLAN_SD_CLIP)
        return float((-mu / sd).max())

    def _backward_now(self, plan: np.ndarray) -> tuple[bool, str]:
        """plan_backward's per-frame condition: backward by more than ``backward_std`` predicted std, or, while the plan's own speed at
        t=0 is under STANDSTILL_V, any forward speed below -``standstill_back_v`` m/s."""
        b = self._backward(plan)
        if b > self.backward_std:
            return True, f"{b:.1f} predicted std"
        v = plan[3:PLAN_SHAPE[0] * PLAN_SHAPE[1]:PLAN_SHAPE[1]]
        if abs(float(v[0])) < STANDSTILL_V:
            back = -float(v.min())
            if back > self.standstill_back_v:
                return True, f"{back:.2f} m/s while stopped"
        return False, ""

    def update(self, outputs: np.ndarray, new_img: np.ndarray | None = None, now: float | None = None,
               frame_id: tuple | None = None) -> list[Finding]:
        """``frame_id``: the comma four's camera frame id(s) of ``new_img``, or None when the client does not send one (every identical
        frame then counts, as before frame ids existed)."""
        now = time.monotonic() if now is None else now
        found: list[Finding] = []
        out = np.asarray(outputs, dtype=np.float32).reshape(-1)
        prev_id = self._prev_frame_id
        periods = max((a - b for a, b in zip(frame_id, prev_id)), default=1) \
            if frame_id is not None and prev_id is not None and len(frame_id) == len(prev_id) else 1
        periods = periods if 1 < periods <= JUMP_GAP_PERIODS else 1

        img_changed = True
        if new_img is not None:
            img_changed = not self._same_frame(new_img)
            resent = frame_id is not None and frame_id == self._prev_frame_id
            self._prev_frame_id = frame_id
            if img_changed:
                self._same_img = 0
            elif not resent:
                self._same_img += 1
            if self._same_img >= self.freeze_frames:
                self._emit(found, Finding("frozen_camera", f"input frame identical for {self._same_img + 1} frames", "error"), now)

        if float(np.abs(out).max()) > RANGE_LIMIT:
            self._emit(found, Finding("range", f"|output| max {float(np.abs(out).max()):.3g}", "error"), now)

        plan = out[self.plan]
        chestnut = plan.size == 2 * PLAN_SHAPE[0] * PLAN_SHAPE[1]
        if chestnut:
            anchor = float(np.abs(plan[0:3]).max())
            if anchor > self.anchor_limit:
                self._emit(found, Finding("plan_anchor", f"plan position at t=0 is {anchor:.3g} m from the car", "error"), now)
        if self._prev_plan is not None:
            if np.array_equal(plan, self._prev_plan):
                self._same_plan += 1
                self._jumps = 0
                if self._same_plan >= self.freeze_frames and img_changed:
                    self._emit(found, Finding("frozen_output", f"plan identical for {self._same_plan + 1} frames "
                                                               "while the input changed", "error"), now)
            else:
                self._same_plan = 0
                delta = self._plan_delta(plan, self._prev_plan)
                self._jump.trim = not chestnut or self._plan_speed(plan, self._prev_plan) >= self.jump_slow_speed
                self._jump.periods = periods
                z = self._jump.score(delta / periods)
                self._jumps = self._jumps + 1 if z > self.z_limit else 0
                if self._jumps >= self._jump_frames(plan, self._prev_plan, chestnut):
                    self._emit(found, Finding("plan_jump", f"plan changed {delta:.3g} ({z:.0f} robust sigma)"), now)
        self._prev_plan = plan.copy()

        self._frames += 1
        if chestnut and self._frames > self._jump.warmup:
            back, why = self._backward_now(plan)
            self._back = self._back + 1 if back else 0
            if self._back >= self.backward_frames:
                self._emit(found, Finding("plan_backward", f"plan backward {why} for {self._back} frames", "error"), now)

        hidden = out[self.hidden]
        norm = float(np.linalg.norm(hidden))
        z = self._drift.score(norm)
        if z > self.z_limit:
            self._emit(found, Finding("state_drift", f"hidden-state norm {norm:.3g} ({z:.0f} robust sigma)"), now)
        elif hidden.size == HIDDEN_SIZE and norm > self.state_norm_max:
            self._emit(found, Finding("state_drift", f"hidden-state norm {norm:.3g} over the ceiling {self.state_norm_max:.3g}"), now)
        return found
