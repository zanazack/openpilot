"""Deployment profiles for the two planned hardware configurations.

A: comma four + Intel PTL X9 NUC + the comma "Rivian A" harness. openpilot/sunnypilot steers (torque); Rivian's own
   adaptive cruise keeps controlling speed, so a model hiccup cannot cause a gas/brake command.
B: comma four + Intel PTL X9 NUC + xnor Extreme Dev Kit (replaces the comma harness). Adds openpilot longitudinal
   (gas/brake), angle steering and blind-spot-gated lane changes, so model latency and fallback matter more and the
   limits below are stricter. Only adopt B after A has passed docs/VALIDATION.md.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Profile:
    name: str
    description: str
    longitudinal: bool  # openpilot controls gas/brake
    deadline_ms: float  # per-frame deadline at the comma four
    max_consecutive_misses: int
    max_miss_ratio: float  # over a 100-frame window
    cooldown_s: float  # time in fallback before retrying the node
    slow_frame_ms: float  # node-side total above this is flagged and flight-recorded
    require_radar_shadow: bool  # radar shadow evidence required before an accel correction is allowed
    # Careful-driver longitudinal shape. Lower than PlanParams defaults (1.0 m/s^2, 0.9 m/s^3, 1.8 s).
    # max_decel stays 2.5 in the planner so a closing lead can still stop. These numbers never raise that.
    # max_jerk is the comfort ramp only; emergency braking keeps the stock 2.7 m/s^3 ramp (speedplan.emergency_jerk).
    comfort_accel_mps2: float = 0.6
    max_jerk_mps3: float = 0.45
    following_gap_s: float = 2.5
    min_following_gap_s: float = 2.2
    eco_level: str = "max"  # lowest time-value in r1t.ECO_LEVELS: efficient cruise, still under the limit and the lead
    publish_longitudinal_request: bool = False  # B may publish a request. Neither profile commands the pedals from Mind Pro.

    def plan_params(self):
        """Advice for both profiles. Only B publishes it as a longitudinal request, and only the comma four could apply it.
        Regen-shaped slowdowns are B only: in A, Rivian's ACC holds the speed and the regen advice is a driver prompt (navadvisor)."""
        from .speedplan import PlanParams
        return PlanParams(comfort_accel=self.comfort_accel_mps2, max_jerk=self.max_jerk_mps3,
                          headway_s=self.following_gap_s, min_headway_s=self.min_following_gap_s, eco_level=self.eco_level,
                          regen_shaping=self.longitudinal, regen_coast=self.longitudinal)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["capabilities"] = self.capabilities()
        d["adapters_active"] = False  # shipped default; serve --adapters-active is an explicit opt-in
        d["longitudinal_actuation"] = False  # this process never commands the pedals
        return d

    def capabilities(self) -> dict[str, str]:
        """What this profile turns on. ``on`` runs now. ``shadow`` watches and does not actuate.
        ``withheld`` is implemented but not allowed to move the pedals. ``future`` needs hardware that is not on the harness."""
        gas = ("withheld" if self.longitudinal else "off")
        return {
            "big_model_inference": "on",
            "silent_failure_fallback": "on",
            "steering_plan": "on",
            "radar_chassis_lane_sign_shadow": "shadow",
            "blind_spot_shadow": "shadow",  # listened for; not harness-confirmed until 0x350 is captured
            "nav_efficiency_advice": "shadow",
            "careful_accel_advice": "shadow",
            "path_intrusion_alert": "shadow",
            "pedestrian_animal_classes": "alert",   # D-24: live detector, driver alerts on the comma four; never brakes
            "hazard_brake": "shadow",               # what the hazard logic would request, logged; Profile B braking is a later, gated design
            "driver_monitoring": "comma four",
            "panda_safety": "comma four",
            "gas_brake_command": gas,
            "longitudinal_request": "published, comma four only" if self.publish_longitudinal_request else "off",
            "accel_adapter": "withheld" if self.longitudinal else "off",
            "curvature_adapter": "off",  # only if the operator passes --adapters-active
            "surround_cameras": "future",
            "corner_radar_tracks": "future",
            "ultrasonics": "future",
            "rivian_gnss": "future",
        }

    def accel_adapter_allowed(self, radar_fresh: bool) -> bool:
        """Profile A never corrects acceleration. Profile B may, only while a radar shadow snapshot is fresh.
        The operator must also pass ``--adapters-active``. That flag stays off unless set."""
        return bool(self.longitudinal and (not self.require_radar_shadow or radar_fresh))


PROFILES: dict[str, Profile] = {
    # Deadlines: the frame period is 50 ms. Split mode with FP32 heads measures ~23.4 ms node compute at 20 Hz (p99 ~26) on the reference
    # laptop plus ~4 ms to move 393 KB + 74 KB over gigabit Ethernet, so 42/40 ms leaves a few ms of jitter margin while a plan
    # still lands before the next camera frame. slow_frame_ms flags node-side frames well above that 23 ms. (With
    # --policy-precision f32, compute is ~29 ms: raise the deadlines by ~5 ms.)
    "A": Profile("A", "comma four + Mind Pro + comma harness (steering only; Rivian ACC for speed)",
                 False, 42.0, 2, 0.05, 10.0, 36.0, False),   # 2 misses: decision D-1b (2026-12-03, was 3)
    "B": Profile("B", "comma four + Mind Pro + xnor Extreme Dev Kit (gas/brake withheld until radar shadow is fresh; not road-tested)",
                 True, 40.0, 2, 0.02, 15.0, 34.0, True, publish_longitudinal_request=True),
}


def g2_link_ok(rtt_p99_ms: float, misses: int, profile: str | None = None) -> bool:
    """Gate G2 / C-7 on the real link (decision D-32): round-trip p99 below the active profile's deadline and no deadline miss."""
    return rtt_p99_ms < get_profile(profile).deadline_ms and misses == 0


def get_profile(name: str | None) -> Profile:
    key = (name or "A").upper()
    if key not in PROFILES:
        raise ValueError(f"unknown profile {name!r}; choose from {sorted(PROFILES)}")
    return PROFILES[key]


# Fallback limits the comma four enforces, and which direction is stricter: (field, pick the stricter of two values).
_LIMIT_FIELDS = (("deadline_ms", min), ("max_consecutive_misses", min), ("max_miss_ratio", min), ("cooldown_s", max))


def _strictest_limits() -> dict:
    return {f: pick(getattr(p, f) for p in PROFILES.values()) for f, pick in _LIMIT_FIELDS}


def _valid_limit(field: str, v) -> float | int | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or v in (float("inf"), float("-inf")):
        return None
    if field == "deadline_ms":
        return float(v) if v > 0 else None
    if field == "max_consecutive_misses":
        return int(v) if v >= 1 else None          # int() floors a fractional count: stricter
    if field == "max_miss_ratio":
        return float(v) if 0 <= v < 1 else None
    return float(v) if v >= 0 else None


def client_limits(advertised: dict | None, local_name: str | None = None) -> tuple[dict, list[str]]:
    """Deadline, miss count, miss ratio and cooldown for the comma four: per field, the stricter of its local profile and the HELLO.

    The local profile is ``local_name`` (the comma four's own setting). Without one, it is the local copy of the profile the node
    names. If that name is unknown too, the strictest of all local profiles is used. A HELLO can therefore tighten a limit
    but never loosen one, and a missing or malformed field keeps the local value. Returns ``(limits, mismatches)``. Log the
    mismatches.
    """
    adv = advertised if isinstance(advertised, dict) else {}
    notes = []
    name = local_name or adv.get("name")
    key = str(name).upper() if name is not None else None
    if key in PROFILES:
        local = {f: getattr(PROFILES[key], f) for f, _ in _LIMIT_FIELDS}
    else:
        local = _strictest_limits()
        notes.append(f"profile {name!r} is not a local profile; using the strictest local limits")
    if local_name and adv.get("name") is not None and str(adv.get("name")).upper() != key:
        notes.append(f"node advertises profile {adv.get('name')!r}, local profile is {key!r}")
    out = {}
    for f, pick in _LIMIT_FIELDS:
        raw = adv.get(f)
        v = _valid_limit(f, raw)
        out[f] = local[f] if v is None else pick(local[f], v)
        if raw is None:
            continue
        if v is None:
            notes.append(f"{f}: node sent invalid {raw!r}; using local {local[f]}")
        elif out[f] != v:
            notes.append(f"{f}: node sent looser {v}; using local {local[f]}")
        elif v != local[f]:
            notes.append(f"{f}: node sent stricter {v} than local {local[f]}; using {v}")
    return out, notes
