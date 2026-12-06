"""Camera image-quality monitor on the warped frames the node already receives. A confirmed episode falls back (decision D-7).

Per frame and per camera (road, wide) it computes, on channel 0 of the model's 6-channel YUV420 frame (one of the four Y sub-samples,
128 x 256 for the 512 x 256 model frame):

* ``blocked``         a large share of the below-horizon area has been flat (8 x 8 cells with almost no texture) and static for
                      ``STATIC_FRAMES`` frames in a row: a covered lens, mud, a sticker, a hand. Only assessed in a lit scene (median
                      luma >= ``LIT_Y``): at night compressed road video is just as flat and static, so there it is not assessed
                      (``dark`` / ``low_contrast`` still catch a fully covered lens)
* ``blur``            fine-scale gradient energy is small against the coarse-scale one (a defocused or smeared image keeps its coarse
                      structure and loses its fine one); contrast-invariant
* ``glare``           a large share of saturated pixels (sun, headlights, reflections)
* ``low_contrast``    the 2nd-98th percentile luma range is small (fog, a washed-out or uniformly lit picture)
* ``dark``            mean luma is very low (lens covered at night, failed exposure)
* ``structure_loss``  the coarse picture is uncorrelated with the previous frame's (corrupted or scrambled frames)

Each check gives a score in [0, 1] (0.5 at its threshold); a check whose score reaches 0.5 sets its bit in the frame's ``code`` and the
frame's ``confidence`` is the largest score. The ``camera degraded`` advisory is debounced: raised when ``ON_OF`` of the last ``ON_WINDOW``
frames were degraded, cleared after ``OFF_FRAMES`` clean frames in a row. Thresholds come from scripts/camera_health_eval.py on real
public driving video (docs/REQUIREMENTS.md, PR-02). Frames smaller than ``MIN_SHAPE`` (test models) are not monitored.

While the episode is raised the node puts integrity code ``camera_degraded`` on every RESULT (decision D-7): the comma four drops the
big-model plan for the small on-device model, through the same path and governor cooldown as ``frozen_camera``, and raises the
reason. The small model looks through the same camera, so this only removes the big-model plan on a degraded picture; openpilot's own
camera-fault handling stays the final safety net. Each session (connect, re-attach after the cooldown, state reset) confirms afresh:
the comma four sends no frames while it is on the small model, so an episode carried over could never clear.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

CHECKS = ("blocked", "blur", "glare", "low_contrast", "dark", "structure_loss")
BIT = {k: 1 << i for i, k in enumerate(CHECKS)}
MIN_SHAPE = (64, 128)         # channel-0 rows, cols below which a frame is not monitored
HORIZON_FRAC = 0.25           # rows above this share of the frame are sky/horizon: flat by nature, not used for ``blocked``
CELL = 8                      # cell size (pixels of the 2x-subsampled channel 0) for the flatness map
FLAT_STD = 1.5                # a cell with a luma std under this is flat
STATIC_DY = 2.0               # ... and static when its mean moved less than this since the previous frame
STATIC_FRAMES = 20            # flat and static this many frames in a row (1 s at 20 Hz): the cell counts as blocked
LIT_Y = 60                    # ``blocked`` is assessed only when the camera's median luma is at least this
SAT_Y = 250                   # luma at or over this is saturated

# score = 0.5 at the threshold. "high" checks grow with the value, "low" checks with its inverse. From 13 real segments (2 x 1200 frames
# each, scripts/camera_health_eval.py, docs/REQUIREMENTS.md PR-02): clean minimum sharpness 3.1, contrast 26, mean luma 25, saturated
# share <= 0.0001; static-flat share <= 0.21 in lit scenes.
THRESHOLDS = {"blocked": 0.25, "blur": 2.0, "glare": 0.03, "low_contrast": 18.0, "dark": 12.0, "structure_loss": 0.15}
ON_WINDOW, ON_OF, OFF_FRAMES = 10, 8, 40
FALLBACK_NOTE = "integrity camera_degraded while the episode is raised (decision D-7)"


@dataclass
class CameraState:
    code: int = 0                       # bitmask of CHECKS, any camera
    confidence: float = 0.0             # largest check score this frame (>= 0.5: degraded)
    advisory: bool = False              # the debounced "camera degraded" advisory
    event: str | None = None            # "raised", "changed" (new checks during an episode), "cleared" or None
    monitored: bool = True
    per_camera: list[int] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)

    @property
    def names(self) -> list[str]:
        return code_names(self.code)


def code_names(code: int) -> list[str]:
    return [k for k in CHECKS if code & BIT[k]]


def _scores(f: dict[str, float], th: dict[str, float]) -> dict[str, float]:
    def hi(x, t):
        return min(1.0, 0.5 * x / t)

    def lo(x, t):
        return min(1.0, 0.5 * t / max(x, 1e-6))
    return {"blocked": hi(f["blocked"], th["blocked"]), "blur": lo(f["sharpness"], th["blur"]), "glare": hi(f["saturated"], th["glare"]),
            "low_contrast": lo(f["contrast"], th["low_contrast"]), "dark": lo(f["mean"], th["dark"]),
            "structure_loss": lo(f["ncc"], th["structure_loss"]) if f["ncc"] == f["ncc"] else 0.0}


@dataclass
class _CamState:
    coarse: np.ndarray | None = None      # mean-removed coarse picture of the previous frame
    cell_mean: np.ndarray | None = None
    run: np.ndarray | None = None         # frames in a row each cell has been flat and static


def frame_features(y: np.ndarray, state: _CamState | None = None) -> tuple[dict[str, float], _CamState]:
    """Features of one camera's channel 0 (uint8 [H, W]) given the previous frame's state; returns them and this frame's state."""
    st = state or _CamState()
    h, w = y.shape
    ys = y[::2, ::2]
    n = ys.size
    hist = np.bincount(ys.reshape(-1), minlength=256)
    cdf = np.cumsum(hist)
    p2, p50, p98 = (int(np.searchsorted(cdf, q * n)) for q in (0.02, 0.5, 0.98))
    mean = float(hist @ np.arange(256)) / n
    r0 = int(round(HORIZON_FRAC * ys.shape[0] / CELL)) * CELL
    rows, cols = (ys.shape[0] - r0) // CELL, ys.shape[1] // CELL
    cells = ys[r0:r0 + rows * CELL, :cols * CELL].astype(np.float32).reshape(rows, CELL, cols, CELL)
    cm = cells.mean(axis=(1, 3))
    cv = (cells * cells).mean(axis=(1, 3)) - cm * cm
    flat = cv < FLAT_STD * FLAT_STD
    if st.cell_mean is not None and st.cell_mean.shape == cm.shape:
        run = np.where(flat & (np.abs(cm - st.cell_mean) < STATIC_DY), st.run + 1, 0)
    else:
        run = np.zeros(cm.shape, np.int32)
    blocked = float(np.mean(run >= STATIC_FRAMES)) if p50 >= LIT_Y else 0.0
    yf = y.astype(np.float32)
    e1 = float(np.mean(np.square(yf[:, 1:] - yf[:, :-1])) + np.mean(np.square(yf[1:] - yf[:-1])))
    y4 = yf[:h - h % 4, :w - w % 4].reshape(h // 4, 4, w // 4, 4).mean(axis=(1, 3))
    e4 = float(np.mean(np.square(y4[:, 1:] - y4[:, :-1])) + np.mean(np.square(y4[1:] - y4[:-1]))) / 16.0
    sharp = e1 / e4 if e4 > 1e-6 else float("inf")
    coarse = y4[::2, ::2].reshape(-1)
    coarse = coarse - coarse.mean()
    ncc = float("nan")
    prev = st.coarse
    if prev is not None and prev.size == coarse.size:
        den = float(np.sqrt((coarse @ coarse) * (prev @ prev)))
        ncc = float(coarse @ prev) / den if den > 1e-3 else 0.0
    return ({"mean": mean, "median": float(p50), "contrast": float(p98 - p2), "saturated": float(n - cdf[SAT_Y - 1]) / n,
             "blocked": blocked, "sharpness": sharp, "ncc": ncc}, _CamState(coarse, cm, run))


class CameraHealth:
    """Per-frame degraded-state code + confidence and the debounced advisory; the server turns a raised advisory into ``camera_degraded``."""

    def __init__(self, thresholds: dict | None = None, on_window: int = ON_WINDOW, on_of: int = ON_OF, off_frames: int = OFF_FRAMES):
        self.th = {**THRESHOLDS, **(thresholds or {})}
        self.on_of, self.off_frames = on_of, off_frames
        self._hist: deque[bool] = deque(maxlen=on_window)
        self._prev: list[_CamState | None] = []
        self._clean = 0
        self.advisory = False
        self._episode_code = 0
        self.frames = 0
        self.counts = {k: 0 for k in CHECKS}       # degraded frames per check (any camera)
        self.last = CameraState(monitored=False)

    def reset(self) -> bool:
        """New session: forget the previous frame (no structure comparison across a reset) and the debounce window, and end any episode:
        the next session must confirm on its own frames with the same ON_OF-of-ON_WINDOW rule. Returns whether an episode was open."""
        was = self.advisory
        self._prev = []
        self._hist.clear()
        self._clean = 0
        self.advisory, self._episode_code = False, 0
        return was

    def update(self, new_img: np.ndarray | None) -> CameraState:
        if new_img is None or new_img.ndim < 3:
            self.last = CameraState(monitored=False)
            return self.last
        img = new_img.reshape(-1, *new_img.shape[-3:])
        if img.dtype != np.uint8 or img.shape[-2] < MIN_SHAPE[0] or img.shape[-1] < MIN_SHAPE[1]:
            self.last = CameraState(monitored=False)
            return self.last
        if len(self._prev) != img.shape[0]:
            self._prev = [None] * img.shape[0]
        code, conf, per, scores = 0, 0.0, [], {}
        for c in range(img.shape[0]):
            f, self._prev[c] = frame_features(img[c, 0], self._prev[c])
            s = _scores(f, self.th)
            cc = sum(BIT[k] for k, v in s.items() if v >= 0.5)
            per.append(cc)
            code |= cc
            for k, v in s.items():
                scores[k] = max(scores.get(k, 0.0), v)
        conf = max(scores.values())
        self.frames += 1
        for k in code_names(code):
            self.counts[k] += 1
        self._hist.append(code != 0)
        event = None
        if code:
            self._clean = 0
        else:
            self._clean += 1
        if not self.advisory and sum(self._hist) >= self.on_of:
            self.advisory, self._episode_code, event = True, code, "raised"
        elif self.advisory and self._clean >= self.off_frames:
            self.advisory, event = False, "cleared"
        elif self.advisory and code & ~self._episode_code:
            self._episode_code |= code
            event = "changed"
        self.last = CameraState(code, conf, self.advisory, event, True, per, scores)
        return self.last

    @property
    def episode_code(self) -> int:
        return self._episode_code

    def summary(self) -> dict:
        s = self.last
        return {"monitored": s.monitored, "advisory": s.advisory, "code": s.code, "checks": s.names, "confidence": round(s.confidence, 3),
                "episode_checks": code_names(self._episode_code) if self.advisory else [], "frames": self.frames,
                "degraded_frames": dict(self.counts), "fallback": FALLBACK_NOTE}
