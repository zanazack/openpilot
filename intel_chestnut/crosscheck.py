"""Radar vs vision lead cross-check (shadow mode: observes, never actuates).

Why: the Rivian R1T carries a Mando front radar whose tracks are broadcast on a CAN bus the comma harness can read
(``RADAR_TRACK_0x500..0x51f`` in opendbc's Rivian DBC). openpilot's Rivian port parses them but sets
``radarUnavailable = True``. Before anyone lets radar influence braking, we need evidence of how often radar and the
driving model disagree on the lead vehicle. This module turns a stream of (radar tracks, model lead) pairs into
persistent, rate-limited findings plus agreement statistics.

Findings (each must persist ``persist_frames`` consecutive frames, i.e. 250 ms at 20 Hz, to be reported):
  MODEL_MISSED_LEAD   radar has an in-path object closer than ``miss_range`` but the model lead probability is low
  MODEL_PHANTOM_LEAD  the model is confident about a close lead and radar sees nothing in path within range + margin
  DISTANCE_MISMATCH   both see a lead but distances differ by more than max(abs_tol, rel_tol * distance)
Radar blind spots are real (stationary clutter is filtered, short-range mode is ignored to avoid guard-rail phantoms),
so PHANTOM findings are informational evidence, not proof of a model error.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RadarPoint:
    d_rel: float  # longitudinal distance, m
    y_rel: float  # lateral offset, m (left positive)
    v_rel: float  # relative speed, m/s (negative = closing)


@dataclass
class LeadEstimate:
    prob: float
    x: float  # distance ahead, m
    y: float = 0.0
    v: float = 0.0  # absolute speed, m/s


@dataclass
class Finding:
    kind: str
    detail: dict = field(default_factory=dict)


KINDS = ("MODEL_MISSED_LEAD", "MODEL_PHANTOM_LEAD", "DISTANCE_MISMATCH")


def in_path_object(points: list[RadarPoint], half_width: float = 1.7, d_min: float = 2.0,
                   d_max: float = 150.0) -> RadarPoint | None:
    """Closest radar track inside the ego lane corridor."""
    cands = [p for p in points if abs(p.y_rel) <= half_width and d_min <= p.d_rel <= d_max]
    return min(cands, key=lambda p: p.d_rel) if cands else None


class CrossCheck:
    def __init__(self, persist_frames: int = 5, abs_tol: float = 3.0, rel_tol: float = 0.15, miss_range: float = 60.0,
                 phantom_range: float = 50.0, phantom_margin: float = 10.0, prob_hi: float = 0.8, prob_lo: float = 0.3):
        self.persist = persist_frames
        self.abs_tol, self.rel_tol = abs_tol, rel_tol
        self.miss_range, self.phantom_range, self.phantom_margin = miss_range, phantom_range, phantom_margin
        self.prob_hi, self.prob_lo = prob_hi, prob_lo
        self._run: dict[str, int] = {k: 0 for k in KINDS}
        self._active: dict[str, bool] = {k: False for k in KINDS}
        self.frames = 0
        self.agree = 0
        self.both_clear = 0
        self.findings_total: dict[str, int] = {k: 0 for k in KINDS}
        self._dist_err_sum = 0.0

    def _condition(self, radar: RadarPoint | None, lead: LeadEstimate | None) -> dict[str, dict]:
        out: dict[str, dict] = {}
        prob = lead.prob if lead else 0.0
        if radar and radar.d_rel < self.miss_range and prob < self.prob_lo:
            out["MODEL_MISSED_LEAD"] = {"radar_d": radar.d_rel, "radar_v_rel": radar.v_rel, "model_prob": prob}
        if lead and prob > self.prob_hi and lead.x < self.phantom_range and (
                radar is None or radar.d_rel > lead.x + self.phantom_margin):
            out["MODEL_PHANTOM_LEAD"] = {"model_x": lead.x, "model_prob": prob,
                                         "radar_d": radar.d_rel if radar else None}
        if radar and lead and prob > self.prob_hi:
            tol = max(self.abs_tol, self.rel_tol * radar.d_rel)
            if abs(radar.d_rel - lead.x) > tol and "MODEL_PHANTOM_LEAD" not in out:
                out["DISTANCE_MISMATCH"] = {"radar_d": radar.d_rel, "model_x": lead.x, "tol": tol}
        return out

    def update(self, radar_points: list[RadarPoint] | None, lead: LeadEstimate | None) -> list[Finding]:
        """One frame. ``radar_points=None`` means radar data is stale/unavailable: no verdict, no counters."""
        if radar_points is None:
            self._run = {k: 0 for k in KINDS}
            self._active = {k: False for k in KINDS}
            return []
        self.frames += 1
        radar = in_path_object(radar_points)
        cond = self._condition(radar, lead)
        if not cond:
            if radar and lead and lead.prob > self.prob_hi:
                self.agree += 1
                self._dist_err_sum += abs(radar.d_rel - lead.x)
            elif radar is None and (lead is None or lead.prob <= self.prob_hi):
                self.both_clear += 1
        out: list[Finding] = []
        for k in KINDS:
            if k in cond:
                self._run[k] += 1
                if self._run[k] >= self.persist and not self._active[k]:
                    self._active[k] = True
                    self.findings_total[k] += 1
                    out.append(Finding(k, cond[k]))
            else:
                self._run[k] = 0
                self._active[k] = False
        return out

    def summary(self) -> dict:
        n = max(self.frames, 1)
        s = {"radar_frames": self.frames, "agree_frames": self.agree, "clear_frames": self.both_clear,
             "agree_ratio": (self.agree + self.both_clear) / n,
             "mean_abs_dist_err_m": self._dist_err_sum / self.agree if self.agree else 0.0}
        s.update({f"findings_{k.lower()}": v for k, v in self.findings_total.items()})
        return s
