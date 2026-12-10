"""Live hazard logic (D-24): which detections are pedestrians / animals / obstacles in the truck's path, how far, how soon, and what to tell the driver.

Pure numpy, no model: ``hazard_node`` feeds it the detector's boxes for each road-camera frame together with the latest driving-model plan and
the truck's speed, and it returns one ``Verdict`` per frame. The verdict is what goes to the comma four (``encode`` -> the RESULT tensor
``hazard``) and what the shadow brake is computed from.

Geometry. Boxes arrive in full-resolution road-camera pixels. With the road camera's warp ``tfm`` (camera pixels from medmodel pixels, the
matrix modeld already uses) a pixel maps into the calibrated medmodel view (focal 910 px, principal point (256, 47.6) on 512 x 256), where
a ray's slope is its bearing: no extrinsics needed beyond the calibration modeld has. Without ``tfm`` the raw camera centre and focal are used
(calibration yaw / pitch ignored; a few degrees). Range is the smaller of two monocular estimates, so errors go towards warning early:

* size: ``focal x class_height / box_height`` (class heights below are on the low side for the same reason);
* ground contact: the box's bottom edge on a flat road ``camera_height x FL / (v - CY)`` (only below the horizon; pitch errors grow with range).

In path: the object's lateral position at its range against the plan's lateral position at the same distance, with the truck's half width
plus a margin (``in_path_halfwidth_m``; a narrower ``two_wheeler_halfwidth_m`` for bicycles / motorcycles); "near path" adds
``near_path_extra_m`` for people and animals that can step in. Without a plan the corridor is straight ahead.

Vetoes (from the real-video review): a two-wheeler box that is a vehicle's own corner (``part_of_vehicle``) or paint on the road
(``looks_flat``) never enters the tracker. People and animals are never vetoed.

Time to collision assumes the object does not move along the road (people crossing, animals standing): ``range / v_ego``.

Persistence: a box must be matched (IoU) in ``confirm_n`` of the last ``confirm_m`` detector frames before it can raise anything, and a raised
level is held for ``hold_s`` after its condition clears, so one-frame flicker neither alerts nor drops an alert.

Levels: 0 none, 1 info (a confirmed hazard-class object that is not a threat), 2 warn (visual: in path within ``ttc_warn_s`` or near path
within ``ttc_critical_s``; two-wheelers only in path), 3 critical (audible, like a forward collision warning: in path within
``ttc_critical_s``). Below ``min_alert_speed`` nothing alerts.

Shadow brake: for an in-path warn / critical hazard, the deceleration that would stop ``stop_margin_m`` short of it, and the request the
careful planner would make (capped at ``speedplan.PlanParams.max_decel``, ramped at ``speedplan.emergency_jerk``). It is logged and counted;
nothing here or in its callers sends it anywhere (Profile A never brakes; Profile B braking is a later, gated design: docs/HAZARD_DETECTION.md).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .detector import COCO, Det

VERSION = 1
# RESULT tensor "hazard": float32[N_FIELDS]
FIELDS = ("version", "status", "level", "kind", "cls", "range_m", "ttc_s", "lateral_m", "score", "age_ms", "track", "flags")
N_FIELDS = len(FIELDS)
STATUS = ("off", "ok", "starting", "stale", "unavailable")
LEVELS = ("none", "info", "warn", "critical")
KINDS = ("none", "pedestrian", "animal", "obstacle", "large_animal")
FLAG_LOW_LIGHT, FLAG_NO_PLAN, FLAG_NO_SPEED = 1, 2, 4

# The Wednesday class set (joint design with VSCode, 2026-12-03): class -> (kind, typical visible height in m). Heights are on the low side
# of the class (a child, a dog's shoulder): a smaller height gives a shorter range and an earlier warning. COCO has no deer / elk / moose /
# wolf; when they are detected at all they come through as horse / cow / sheep / dog / bear, so horse, cow, sheep and bear are grouped as
# "large animal". Elephant / zebra / giraffe are left out (they only appeared as false detections on the driving segments).
CLASSES: dict[str, tuple[str, float]] = {
    "person": ("pedestrian", 1.5), "bicycle": ("pedestrian", 1.0), "motorcycle": ("pedestrian", 1.1),
    "dog": ("animal", 0.55), "cat": ("animal", 0.25),
    "horse": ("large_animal", 1.5), "sheep": ("large_animal", 0.8), "cow": ("large_animal", 1.3), "bear": ("large_animal", 0.9),
}
KIND_TEXT = {"pedestrian": "PEDESTRIAN AHEAD", "animal": "ANIMAL AHEAD", "large_animal": "LARGE ANIMAL AHEAD", "obstacle": "OBSTACLE AHEAD"}
# vehicles never alert here (openpilot's lead, the radar and the stock AEB own them); their boxes only veto the false "bicycle" /
# "motorcycle" the detector puts on a parked car's rear corner at night (with the two-wheeler path rules: 8 of the 9 night false
# alerts on the real segments gone, docs/HAZARD_DETECTION.md)
VEHICLE_CLASSES = ("car", "truck", "bus")
TWO_WHEELERS = ("bicycle", "motorcycle")

# medmodel view (the calibrated frame the warp produces): openpilot's medmodel intrinsics on 512 x 256
MED_FL, MED_CX, MED_CY = 910.0, 256.0, 47.6
# road camera focal length by sensor resolution (openpilot common/transformations/camera.py)
ROAD_FOCAL = {(1928, 1208): 2648.0, (1344, 760): 1522.0 * 3 / 4}


@dataclass(frozen=True)
class HazardParams:
    score_min: float = 0.35
    vehicle_score_min: float = 0.3     # vehicle boxes used only to veto two-wheelers on a vehicle
    confirm_n: int = 3                 # matched in 3 of the last 5 detector frames at 10 Hz; for_rate() keeps the time window at any rate
    confirm_m: int = 5
    iou_match: float = 0.3
    hold_s: float = 1.0
    ttc_warn_s: float = 4.5
    ttc_critical_s: float = 2.5
    min_alert_speed: float = 3.0       # m/s (11 km/h): no alerts in a parking lot or a queue
    max_range_m: float = 120.0
    in_path_halfwidth_m: float = 1.55  # R1T 2.08 m wide / 2 + 0.5 m: people and animals
    two_wheeler_halfwidth_m: float = 1.30  # + 0.26 m: bicycles / motorcycles ride along or stand parked at the kerb we pass
    near_path_extra_m: float = 1.5     # people and animals only (they step in); not two-wheelers
    camera_height_m: float = 1.22      # openpilot's road-camera height; the R1T mount is higher (measure on the truck)
    stop_margin_m: float = 4.0
    low_light_luma: float = 40.0

    @classmethod
    def for_rate(cls, hz: float, **kw) -> "HazardParams":
        """Persistence in frames for a detector rate, keeping the accepted time behaviour of 3 of 5 frames at 10 Hz (D-24 / D-33): a
        0.5 s window and a confirmation 0.2 s after the first detection. 20 Hz: 5 of the last 10 frames, confirmed on the 5th frame,
        200 ms after the first (the same, with five matches instead of three)."""
        m = max(2, int(round(0.5 * hz)))
        n = min(m, int(round(0.2 * hz)) + 1)
        return cls(confirm_n=n, confirm_m=m, **kw)


@dataclass
class Track:
    id: int
    cls: str
    box: tuple[float, float, float, float]
    score: float
    hits: list[bool] = field(default_factory=list)
    level: int = 0
    level_until: float = 0.0
    alerted: int = 0                   # highest level this track has raised (episode accounting)
    last: "Threat | None" = None       # the latest assessment, kept while a raised level is held


@dataclass
class Threat:
    track: int
    cls: str
    kind: str
    score: float
    range_m: float
    lateral_m: float                   # object centre minus path centre at the object's range (+ right)
    in_path: bool
    near_path: bool
    ttc_s: float | None
    level: int


@dataclass
class ShadowBrake:
    decel_needed: float                # m/s^2 to stop stop_margin_m short of the object; inf if already inside the margin
    decel_request: float               # what the careful planner would request (capped, ramped); never sent
    exceeds_planner: bool              # needed more than the planner may use: stock AEB territory


@dataclass
class Verdict:
    level: int = 0
    threat: Threat | None = None
    threats: list[Threat] = field(default_factory=list)
    shadow: ShadowBrake | None = None
    flags: int = 0


def kind_of(cls: str) -> str | None:
    c = CLASSES.get(cls)
    return c[0] if c else None


def _family(cls: str) -> str | None:
    """Track association key: a cow that the next frame calls a horse (or a dog) is still the same animal."""
    k = kind_of(cls)
    return "animal" if k == "large_animal" else k


def focal_for(cam_w: int, cam_h: int) -> float:
    """The road camera's focal length for its resolution; unknown sensors get the OX03C10 value scaled to the width."""
    return ROAD_FOCAL.get((int(cam_w), int(cam_h)), 2648.0 * cam_w / 1928.0)


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


class Geometry:
    """Camera pixels -> bearing and ground range in the calibrated frame."""

    def __init__(self, cam_w: int, cam_h: int, focal: float | None = None, tfm: np.ndarray | None = None, camera_height_m: float = 1.22):
        self.cam_w, self.cam_h = int(cam_w), int(cam_h)
        self.focal = float(focal or focal_for(cam_w, cam_h))
        self.h = float(camera_height_m)
        self.inv = None
        if tfm is not None:
            m = np.asarray(tfm, dtype=np.float64).reshape(3, 3)
            if np.isfinite(m).all() and abs(np.linalg.det(m)) > 1e-12:
                self.inv = np.linalg.inv(m)

    def ray(self, u: float, v: float) -> tuple[float, float]:
        """(y/x, z/x) of the ray through camera pixel (u, v): lateral slope (+ right) and downward slope."""
        if self.inv is not None:
            p = self.inv @ np.array([u, v, 1.0])
            if p[2] != 0:
                um, vm = p[0] / p[2], p[1] / p[2]
                return (um - MED_CX) / MED_FL, (vm - MED_CY) / MED_FL
        return (u - self.cam_w / 2) / self.focal, (v - self.cam_h / 2) / self.focal

    def range_of(self, d: Det, height_m: float) -> float:
        size = self.focal * height_m / max(d.y2 - d.y1, 1.0)
        _, down = self.ray(d.cx, d.y2)
        ground = self.h / down if down > 0.01 else float("inf")
        return float(min(size, ground))

    def lateral_of(self, d: Det, rng: float) -> tuple[float, float]:
        """Object centre lateral offset (m, + right) at range ``rng`` and its half width (m)."""
        yc, _ = self.ray(d.cx, d.y2)
        yl, _ = self.ray(d.x1, d.y2)
        yr, _ = self.ray(d.x2, d.y2)
        return float(yc * rng), float(abs(yr - yl) * rng / 2)


def part_of_vehicle(d: Det, vehicles: list[Det], inside: float = 0.5, bottom_tol: float = 0.25) -> bool:
    """A bicycle / motorcycle box mostly inside a car / truck / bus box that stands on the same ground row: the vehicle's own corner. A
    two-wheeler ahead of a farther vehicle stands lower in the image and is kept; people and animals are never vetoed this way (a person
    stepping out beside a parked car must still alert)."""
    if d.cls not in TWO_WHEELERS:
        return False
    area = max((d.x2 - d.x1) * (d.y2 - d.y1), 1e-6)
    for v in vehicles:
        ix = max(0.0, min(d.x2, v.x2) - max(d.x1, v.x1))
        iy = max(0.0, min(d.y2, v.y2) - max(d.y1, v.y1))
        if ix * iy / area >= inside and abs(d.y2 - v.y2) <= bottom_tol * (v.y2 - v.y1):
            return True
    return False


def looks_flat(d: Det, geom: "Geometry", height_m: float, ratio: float = 0.5, near_m: float = 40.0) -> bool:
    """A bicycle / motorcycle box far too short for its class at the range its ground contact gives: a bicycle-lane symbol painted on the
    road (3 of the 12 alerts on the real segments; measured ratios 0.41-0.43). A box cut by the image bottom is judged from its top edge
    instead: an upright two-wheeler whose top is that far below the horizon would be close enough to fill much more of the frame, and
    wider. Only two-wheelers: a person or an animal lying on the road is short too, and must still alert."""
    if d.cls not in TWO_WHEELERS:
        return False
    h_px = d.y2 - d.y1
    _, down_top = geom.ray(d.cx, d.y1)
    if d.y2 < geom.cam_h - 4:
        _, down = geom.ray(d.cx, d.y2)
        if down <= 0.01:
            return False
        rng = geom.h / down
        return rng <= near_m and h_px < ratio * geom.focal * height_m / rng
    if height_m >= geom.h or down_top <= 0.01:
        return False
    rng = (geom.h - height_m) / down_top
    full = geom.focal * height_m / rng
    return h_px < 0.25 * full and (d.x2 - d.x1) < geom.focal * 0.5 / rng


def path_lateral(plan_xy: np.ndarray | None, x: float) -> float:
    """The plan's lateral offset at distance ``x`` (linear in between, held beyond the last point); 0 without a plan."""
    if plan_xy is None or len(plan_xy) < 2:
        return 0.0
    px, py = plan_xy[:, 0], plan_xy[:, 1]
    order = np.argsort(px)
    return float(np.interp(x, px[order], py[order]))


def shadow_brake(v_ego: float, rng: float, prev_request: float, dt: float, stop_margin_m: float = 4.0) -> ShadowBrake:
    """The brake request the careful planner would make for a stationary object ``rng`` ahead. Logged, never sent."""
    from .speedplan import PlanParams, emergency_jerk
    p = PlanParams()
    d = rng - stop_margin_m
    need = v_ego * v_ego / (2.0 * d) if d > 0 else float("inf")
    target = min(need, p.max_decel)
    req = min(target, prev_request + emergency_jerk(p) * max(dt, 0.0))
    return ShadowBrake(float(need), float(max(req, 0.0)), bool(need > p.max_decel))


class HazardTracker:
    """Detections per detector frame -> confirmed tracks -> the frame's ``Verdict``."""

    def __init__(self, params: HazardParams | None = None):
        self.p = params or HazardParams()
        self.tracks: list[Track] = []
        self._next = 1
        self._shadow_req = 0.0
        self._t_prev: float | None = None
        self.vetoed = {"vehicle": 0, "flat": 0}

    def reset(self) -> None:
        self.tracks.clear()
        self._shadow_req = 0.0
        self._t_prev = None

    def _associate(self, dets: list[Det]) -> list[tuple[Track, Det | None]]:
        pairs, used = [], set()
        for tr in self.tracks:
            best, best_iou = None, self.p.iou_match
            for i, d in enumerate(dets):
                if i in used or _family(d.cls) != _family(tr.cls):
                    continue
                o = iou(tr.box, (d.x1, d.y1, d.x2, d.y2))
                if o >= best_iou:
                    best, best_iou = i, o
            if best is not None:
                used.add(best)
            pairs.append((tr, dets[best] if best is not None else None))
        for i, d in enumerate(dets):
            if i not in used:
                tr = Track(self._next, d.cls, (d.x1, d.y1, d.x2, d.y2), d.score)
                self._next += 1
                self.tracks.append(tr)
                pairs.append((tr, d))
        return pairs

    def update(self, dets: list[Det], t: float, geom: Geometry, v_ego: float | None, plan_xy: np.ndarray | None = None,
               luma_mean: float | None = None) -> Verdict:
        p = self.p
        dt = 0.0 if self._t_prev is None else t - self._t_prev
        self._t_prev = t
        flags = (FLAG_NO_PLAN if plan_xy is None else 0) | (FLAG_NO_SPEED if v_ego is None else 0)
        if luma_mean is not None and luma_mean < p.low_light_luma:
            flags |= FLAG_LOW_LIGHT
        v = float(v_ego) if v_ego is not None and np.isfinite(v_ego) else 0.0
        vehicles = [d for d in dets if d.cls in VEHICLE_CLASSES and d.score >= p.vehicle_score_min]
        cand = [d for d in dets if kind_of(d.cls) and d.score >= p.score_min]
        dets = []
        for d in cand:
            if part_of_vehicle(d, vehicles):
                self.vetoed["vehicle"] += 1
            elif looks_flat(d, geom, CLASSES[d.cls][1]):
                self.vetoed["flat"] += 1
            else:
                dets.append(d)
        threats = []
        for tr, d in self._associate(dets):
            tr.hits.append(d is not None)
            del tr.hits[:-p.confirm_m]
            if d is not None:
                tr.box, tr.score, tr.cls = (d.x1, d.y1, d.x2, d.y2), d.score, d.cls
            confirmed = sum(tr.hits) >= p.confirm_n
            lvl = 0
            th = None
            if confirmed and d is not None:
                kind, height = CLASSES[d.cls]
                rng = geom.range_of(d, height)
                if rng <= p.max_range_m:
                    lat, half = geom.lateral_of(d, rng)
                    off = lat - path_lateral(plan_xy, rng)
                    gap = abs(off) - half
                    two = d.cls in TWO_WHEELERS
                    in_path = gap <= (p.two_wheeler_halfwidth_m if two else p.in_path_halfwidth_m)
                    near = in_path or (not two and gap <= p.in_path_halfwidth_m + p.near_path_extra_m)
                    ttc = rng / v if v > 0.1 else None
                    lvl = 1
                    if v >= p.min_alert_speed and ttc is not None:
                        if in_path and ttc <= p.ttc_critical_s:
                            lvl = 3
                        elif (in_path and ttc <= p.ttc_warn_s) or (near and ttc <= p.ttc_critical_s):
                            lvl = 2
                    th = Threat(tr.id, d.cls, kind, d.score, rng, off, in_path, near, ttc, lvl)
            if lvl >= tr.level or t >= tr.level_until:          # rise at once; fall only after the hold
                tr.level = lvl
                if lvl > 0:
                    tr.level_until = t + p.hold_s
            if th is not None:
                tr.last = th
            if tr.last is not None and (th is not None or tr.level > 0):
                tr.last.level = tr.level
                threats.append(tr.last)
            tr.alerted = max(tr.alerted, tr.level)
        self.tracks = [tr for tr in self.tracks if any(tr.hits) or t < tr.level_until]
        threats.sort(key=lambda h: (-h.level, h.ttc_s if h.ttc_s is not None else 1e9, h.range_m))
        top = threats[0] if threats else None
        level = top.level if top else 0
        shadow = None
        if top is not None and top.in_path and top.level >= 2:
            shadow = shadow_brake(v, top.range_m, self._shadow_req, dt, p.stop_margin_m)
            self._shadow_req = shadow.decel_request
        else:
            self._shadow_req = 0.0
        return Verdict(level, top, threats, shadow, flags)


def encode(status: str, verdict: Verdict | None = None, age_ms: float = 0.0) -> np.ndarray:
    """The RESULT tensor ``hazard`` (float32[N_FIELDS], layout ``FIELDS``)."""
    v = np.zeros(N_FIELDS, np.float32)
    v[0], v[1], v[6] = VERSION, STATUS.index(status), -1.0
    v[4] = -1.0
    if status == "ok" and verdict is not None:
        v[2], v[11] = verdict.level, verdict.flags
        t = verdict.threat
        if t is not None and verdict.level > 0:
            v[3] = KINDS.index(t.kind)
            v[4] = COCO.index(t.cls) if t.cls in COCO else -1
            v[5], v[6], v[7], v[8], v[10] = t.range_m, t.ttc_s if t.ttc_s is not None else -1.0, t.lateral_m, t.score, t.track
    v[9] = age_ms
    return v


def decode(vec) -> dict | None:
    """``encode`` inverted on the comma four; None for anything that is not a version-1 vector of the right length."""
    try:
        a = np.asarray(vec, dtype=np.float32).reshape(-1)
    except (TypeError, ValueError):
        return None
    if a.size < N_FIELDS or not np.isfinite(a[:N_FIELDS]).all() or int(a[0]) != VERSION:
        return None
    st, lvl, kind = int(a[1]), int(a[2]), int(a[3])
    if not (0 <= st < len(STATUS) and 0 <= lvl < len(LEVELS) and 0 <= kind < len(KINDS)):
        return None
    cls = int(a[4])
    return {"status": STATUS[st], "level": lvl, "kind": KINDS[kind], "cls": COCO[cls] if 0 <= cls < len(COCO) else None,
            "range_m": float(a[5]), "ttc_s": float(a[6]) if a[6] >= 0 else None, "lateral_m": float(a[7]), "score": float(a[8]),
            "age_ms": float(a[9]), "track": int(a[10]), "flags": int(a[11])}
