"""Hazard detector (shadow mode): YOLOX decoding, NMS, class groups and a corridor-based hazard verdict.

The detector itself is an Apache-2.0 YOLOX ONNX run through OpenVINO on the iGPU or NPU (measured: 5 Hz YOLOX-s at 640 px next to the driving model costs
< 1 ms of driving p99 on the reference laptop; on the CPU it costs ~6 ms, so never the CPU; docs/FSD_ROADMAP.md). This module is the pure part: pre/post-processing
and the rules, so they can be tested without a model.

What it is for: WARNINGS about people, cyclists, animals and vehicles in the lane corridor. What it is not: a distance estimator (monocular size is a rough proxy only),
a replacement for the factory AEB, or something that brakes the truck. COCO has no deer or elk; large animals show up as cow/horse/sheep/bear/dog at best.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
        "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis",
        "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife",
        "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed",
        "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock",
        "vase", "scissors", "teddy bear", "hair drier", "toothbrush"]
VULNERABLE = {"person": 1.7, "bicycle": 1.5, "motorcycle": 1.5}                      # class -> typical height (m), only for a rough range proxy
ANIMALS = {"dog": 0.6, "horse": 1.6, "cow": 1.5, "sheep": 0.9, "bear": 1.0, "bird": 0.3, "cat": 0.3, "elephant": 3.0}
VEHICLES = {"car": 1.5, "truck": 3.0, "bus": 3.2}
SIGNS = {"stop sign": 0.75, "traffic light": 0.9}
GROUPS = {**{k: "vulnerable" for k in VULNERABLE}, **{k: "animal" for k in ANIMALS}, **{k: "vehicle" for k in VEHICLES}, **{k: "sign" for k in SIGNS}}
HEIGHTS = {**VULNERABLE, **ANIMALS, **VEHICLES, **SIGNS}


@dataclass
class Det:
    cls: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def h(self) -> float:
        return self.y2 - self.y1


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float]:
    """HWC uint8 RGB image -> NCHW float32 BGR 0..255 square input (YOLOX convention, gray 114 padding) and the scale used."""
    from PIL import Image
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    rs = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR))
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[:nh, :nw] = rs
    x = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32)[None]
    return np.ascontiguousarray(x), r


_GRIDS: dict = {}


def _grid(h: int, w: int, strides) -> tuple[np.ndarray, np.ndarray]:
    key = (h, w, tuple(strides))
    if key not in _GRIDS:
        grids, ss = [], []
        for s in strides:
            gx, gy = np.meshgrid(np.arange(w // s), np.arange(h // s))
            grids.append(np.stack([gx, gy], 2).reshape(-1, 2))
            ss.append(np.full((gx.size, 1), s))
        _GRIDS[key] = (np.concatenate(grids).astype(np.float32), np.concatenate(ss).astype(np.float32))
    return _GRIDS[key]


def decode(raw: np.ndarray, size, strides=(8, 16, 32)) -> np.ndarray:
    """Raw YOLOX head output [1, N, 85] -> [N, 85] with boxes as cx, cy, w, h in input pixels (grid offsets and exp(wh) applied).
    ``size``: the square input side, or ``(height, width)`` for a rectangular input (the live detector runs 416 x 640)."""
    h, w = (size, size) if np.isscalar(size) else (int(size[0]), int(size[1]))
    out = raw[0].copy()
    g, s = _grid(h, w, strides)
    if len(g) != len(out):
        raise ValueError(f"output has {len(out)} anchors, expected {len(g)} for size {size}")
    out[:, :2] = (out[:, :2] + g) * s
    out[:, 2:4] = np.exp(out[:, 2:4]) * s
    return out


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float = 0.45) -> list[int]:
    order = scores.argsort()[::-1]
    keep = []
    while len(order):
        i = order[0]
        keep.append(int(i))
        if len(order) == 1:
            break
        rest = order[1:]
        xx1, yy1 = np.maximum(boxes[i, 0], boxes[rest, 0]), np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2, yy2 = np.minimum(boxes[i, 2], boxes[rest, 2]), np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        a_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        a_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        order = rest[inter / np.maximum(a_i + a_r - inter, 1e-9) <= iou]
    return keep


def postprocess(raw: np.ndarray, size: int, scale: float, score_thr: float = 0.35, iou: float = 0.45) -> list[Det]:
    d = decode(raw, size)
    cls_scores = d[:, 5:] * d[:, 4:5]
    cid = cls_scores.argmax(1)
    sc = cls_scores[np.arange(len(d)), cid]
    m = sc > score_thr
    if not m.any():
        return []
    d, cid, sc = d[m], cid[m], sc[m]
    b = np.stack([d[:, 0] - d[:, 2] / 2, d[:, 1] - d[:, 3] / 2, d[:, 0] + d[:, 2] / 2, d[:, 1] + d[:, 3] / 2], 1) / scale
    out = []
    for c in np.unique(cid):                         # class-wise NMS
        idx = np.where(cid == c)[0]
        for k in nms(b[idx], sc[idx], iou):
            j = idx[k]
            out.append(Det(COCO[int(c)], float(sc[j]), *map(float, b[j])))
    return sorted(out, key=lambda x: -x.score)


@dataclass
class SignalObservation:
    """A traffic light the detector saw (FR-06 shadow evaluation only). ``state`` is always "unknown": COCO's "traffic light" class says
    nothing about red / amber / green, and nothing here reads the colour. Never an input to planning, control or any driver advisory."""
    frame: int
    score: float
    x1: float
    y1: float
    x2: float
    y2: float
    state: str = "unknown"


def signal_observations(dets: list[Det], frame: int, min_score: float = 0.35) -> list[SignalObservation]:
    return [SignalObservation(frame, d.score, d.x1, d.y1, d.x2, d.y2) for d in dets if d.cls == "traffic light" and d.score >= min_score]


@dataclass
class Hazard:
    kind: str                # vulnerable / animal / vehicle
    cls: str
    score: float
    lateral: float           # -1 (left edge of the corridor) .. 1 (right edge); |x| <= 1 means inside
    range_m: float | None    # rough monocular proxy from the box height; None if the class has no typical height
    severity: str


def corridor_hazards(dets: list[Det], img_w: int, img_h: int, focal_px: float, corridor_halfwidth_frac: float = 0.22, horizon_frac: float = 0.5,
                     near_m: float = 35.0) -> list[Hazard]:
    """Hazards in the lane corridor (a central band of the image) with a rough range from box height (range ~ f x H / h). Needs the camera focal length in pixels."""
    out = []
    for d in dets:
        g = GROUPS.get(d.cls)
        if g not in ("vulnerable", "animal", "vehicle") or d.y2 < horizon_frac * img_h:
            continue
        lat = (d.cx / img_w - 0.5) / corridor_halfwidth_frac
        rng = focal_px * HEIGHTS[d.cls] / max(d.h, 1.0)
        inside = abs(lat) <= 1.0
        near = rng <= near_m
        if g == "vehicle" and not (inside and near):
            continue
        if g != "vehicle" and abs(lat) > 2.2:
            continue
        sev = "warn" if (g != "vehicle" and (inside or abs(lat) <= 1.6) and near) else ("notice" if g != "vehicle" else "info")
        out.append(Hazard(g, d.cls, d.score, float(lat), float(rng), sev))
    return sorted(out, key=lambda h: (-["info", "notice", "warn"].index(h.severity), h.range_m or 1e9))
