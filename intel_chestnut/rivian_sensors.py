"""Rivian's own perception outputs, as exposed on the CAN buses the harness reaches (shadow-mode safety cross-checks).

The R1T's cameras, corner radars and ultrasonics are inputs to Rivian's perception; they are not on the harness buses. What *is* on
them (verified in opendbc's Rivian DBCs) are Rivian's perception **outputs**, which are an independent second opinion on the road:

| Source (DBC message, address)          | Signals used                                            | Meaning                                         |
|----------------------------------------|---------------------------------------------------------|-------------------------------------------------|
| ACM_AebRequest (0x101)                 | ACM_WarnLevel 0-3, ACM_DbsLevel 0-3, ACM_StopRequest,   | forward-collision warning / brake request from  |
|                                        | ACM_DecelRequest, ACM_OnOffStatus, ACM_FailInfo         | Rivian's stock AEB; FailInfo = camera/radar     |
|                                        |                                                         | temporarily unavailable                         |
| ACM_lkaHbaCmd (0x120)                  | ACM_lkaLaneRecogState 0-3                               | Rivian camera lane recognition (none/L/R/both)  |
| ACM_tsrCmd (0x370)                     | ACM_tsrSpdDisClsMain, ACM_tsrStatus                     | traffic-sign (speed limit) recognition          |
| BSM_BlindSpotIndicator (0x350)         | Left/Right 0 OFF, 1 OBJECT_DETECTED, 2 ACTIVE_WARNING   | corner-radar blind-spot status                  |
| RADAR_TRACK_0x500..0x51f               | AZIMUTH, LONG_DIST, REL_SPEED, STATE, MODE              | Mando front radar tracks                        |

Nothing here controls the vehicle. ``StockPerceptionCheck`` turns persistent disagreements between Rivian's outputs and our model
into findings that are shown on the monitor, logged in the dataset and (for the dangerous ones) flight-recorded.
"""
from __future__ import annotations

from dataclasses import dataclass

from .crosscheck import Finding, LeadEstimate

KINDS = ("STOCK_WARNING_NO_MODEL_LEAD", "STOCK_SENSOR_DEGRADED", "BLINDSPOT_LANE_CHANGE", "LANE_RECOG_MISMATCH", "OVER_SPEED_LIMIT")
MPH_TO_MS, KPH_TO_MS = 0.44704, 1 / 3.6
FAIL_INFO = {0: "normal", 1: "camera temporarily unavailable", 2: "radar temporarily unavailable", 3: "service required"}


@dataclass
class StockPerception:
    warn_level: int = 0          # ACM_WarnLevel
    dbs_level: int = 0           # ACM_DbsLevel
    stop_request: int = 0        # ACM_StopRequest
    decel_request: float = 0.0   # ACM_DecelRequest, m/s^2
    on_off: int = 0              # ACM_OnOffStatus (0 off, 1 FCW, 2 AEB)
    fail_info: int = 0           # ACM_FailInfo
    lane_recog: int = 0          # ACM_lkaLaneRecogState 0 none,1 left,2 right,3 both
    tsr_speed: int = 0           # ACM_tsrSpdDisClsMain (0 = no sign)
    bsm_left: int = 0            # 0 off, 1 object, 2 active warning
    bsm_right: int = 0

    @staticmethod
    def from_dict(d: dict | None) -> "StockPerception | None":
        if not d:
            return None
        keys = StockPerception.__dataclass_fields__
        return StockPerception(**{k: type(keys[k].default)(d[k]) for k in keys if k in d})


@dataclass
class LaneInfo:
    left_prob: float = 0.0
    right_prob: float = 0.0
    change_direction: int = 0   # modelV2.meta.laneChangeDirection: 0 none, 1 left, 2 right
    change_state: int = 0       # modelV2.meta.laneChangeState: 0 off, 1 pre, 2 starting, 3 finishing


class StockPerceptionCheck:
    """Persistent cross-checks between Rivian's perception outputs and the model (shadow mode)."""

    def __init__(self, persist_frames: int = 4, lane_persist_frames: int = 20, lane_prob_hi: float = 0.7,
                 lane_prob_lo: float = 0.2, miss_range: float = 60.0, prob_lo: float = 0.3, tsr_units: str = "mph",
                 over_persist_frames: int = 60, over_tolerance: float = 0.05, over_margin_ms: float = 1.0):
        self.persist = {"STOCK_WARNING_NO_MODEL_LEAD": persist_frames, "STOCK_SENSOR_DEGRADED": 10,
                        "BLINDSPOT_LANE_CHANGE": 2, "LANE_RECOG_MISMATCH": lane_persist_frames,
                        "OVER_SPEED_LIMIT": over_persist_frames}
        self.tsr_to_ms = MPH_TO_MS if tsr_units == "mph" else KPH_TO_MS
        self.over_tolerance, self.over_margin = over_tolerance, over_margin_ms
        self.lane_hi, self.lane_lo, self.miss_range, self.prob_lo = lane_prob_hi, lane_prob_lo, miss_range, prob_lo
        self._run = dict.fromkeys(KINDS, 0)
        self._active = dict.fromkeys(KINDS, False)
        self.frames = 0
        self.totals = dict.fromkeys(KINDS, 0)
        self.stock_warning_frames = 0
        self.bsm_occupied_frames = 0

    def _conditions(self, s: StockPerception, lead: LeadEstimate | None, lane: LaneInfo | None,
                    v_ego: float | None = None, engaged: bool = False) -> dict[str, dict]:
        out: dict[str, dict] = {}
        if engaged and v_ego is not None and s.tsr_speed > 0:
            limit = s.tsr_speed * self.tsr_to_ms  # lawfulness monitor: the system is driving above the recognised limit
            if v_ego > limit * (1 + self.over_tolerance) + self.over_margin:
                out["OVER_SPEED_LIMIT"] = {"v_ego_ms": round(v_ego, 2), "limit_ms": round(limit, 2), "tsr_speed": s.tsr_speed}
        prob = lead.prob if lead else 0.0
        warned = s.warn_level > 0 or s.dbs_level > 0 or s.stop_request == 1 or s.decel_request > 0.5
        if warned and (lead is None or prob < self.prob_lo or lead.x > self.miss_range):
            out["STOCK_WARNING_NO_MODEL_LEAD"] = {"warn_level": s.warn_level, "dbs_level": s.dbs_level,
                                                  "decel_request": s.decel_request, "model_prob": prob}
        if s.fail_info:
            out["STOCK_SENSOR_DEGRADED"] = {"fail_info": s.fail_info, "meaning": FAIL_INFO.get(s.fail_info, "?")}
        if lane and lane.change_direction in (1, 2) and lane.change_state in (1, 2):
            occupied = s.bsm_left if lane.change_direction == 1 else s.bsm_right
            if occupied > 0:
                out["BLINDSPOT_LANE_CHANGE"] = {"direction": "left" if lane.change_direction == 1 else "right",
                                                "bsm": occupied, "change_state": lane.change_state}
        if lane:
            stock_sees = s.lane_recog == 3
            model_sees = lane.left_prob > self.lane_hi and lane.right_prob > self.lane_hi
            model_blind = lane.left_prob < self.lane_lo and lane.right_prob < self.lane_lo
            if (stock_sees and model_blind) or (s.lane_recog == 0 and model_sees):
                out["LANE_RECOG_MISMATCH"] = {"stock_lane_recog": s.lane_recog, "model_left": lane.left_prob,
                                              "model_right": lane.right_prob}
        return out

    def update(self, stock: StockPerception | None, lead: LeadEstimate | None, lane: LaneInfo | None,
               v_ego: float | None = None, engaged: bool = False, lane_trusted: bool = True) -> list[Finding]:
        """``lane_trusted=False`` when openpilot lateral is transmitting ``0x120`` and forcing lane recognition to both.
        That frame is no longer the ACM camera output, so a lane mismatch is not a finding."""
        if stock is None:  # stale/unavailable data: no verdict
            self._run = dict.fromkeys(KINDS, 0)
            self._active = dict.fromkeys(KINDS, False)
            return []
        self.frames += 1
        if stock.warn_level > 0 or stock.dbs_level > 0:
            self.stock_warning_frames += 1
        if stock.bsm_left > 0 or stock.bsm_right > 0:
            self.bsm_occupied_frames += 1
        cond = self._conditions(stock, lead, lane, v_ego, engaged)
        if not lane_trusted:
            cond.pop("LANE_RECOG_MISMATCH", None)
        found: list[Finding] = []
        for k in KINDS:
            if k in cond:
                self._run[k] += 1
                if self._run[k] >= self.persist[k] and not self._active[k]:
                    self._active[k] = True
                    self.totals[k] += 1
                    found.append(Finding(k, cond[k]))
            else:
                self._run[k] = 0
                self._active[k] = False
        return found

    def summary(self) -> dict:
        s = {"stock_frames": self.frames, "stock_warning_frames": self.stock_warning_frames,
             "bsm_occupied_frames": self.bsm_occupied_frames}
        s.update({f"findings_{k.lower()}": v for k, v in self.totals.items()})
        return s


# ------------------------------------------------------------------------------------------------------------- chassis
CHASSIS_KINDS = ("IMU_FAULT", "WHEEL_SLIP", "YAW_CURVATURE_MISMATCH", "BRAKE_PRESSURE_NO_PEDAL")


@dataclass
class DriveState:
    """Powertrain/suspension signals from the harness bus that bear on efficiency (observe-only). Units are the DBC's; scaling of the torque signals
    (axle vs motor) is unconfirmed on the truck, which is why ``energymeter`` fits a scale instead of assuming one."""
    torque_front_nm: float = 0.0       # VDM_OutputTorqueFront (negative = regen)
    torque_rear_nm: float = 0.0        # VDM_OutputTorqueRear
    pedal_pct: float = 0.0             # VDM_AcceleratorPedalPosition
    drive_mode: int = -1               # VDM_AchDriveMode: 0 Eco, 1 OnRoadComfort, 2 OnRoadSport, 3 OffRoad, 4 OffRoadSport, 5 Autonomy
    air_suspension: int = -1           # VDM_AchDriveModeAirSuspension: 0 Kneel, 1 Aero, 2 Design, 3 High, 4 Max
    ride_height_mm: float = 0.0        # mean of VDM_EcasHeightFL/FR/RL/RR (offset from design height)
    ambient_c: float = float("nan")    # BCM_AmbientAirTemperature

    @staticmethod
    def from_dict(d: dict | None) -> "DriveState | None":
        if not d:
            return None
        keys = DriveState.__dataclass_fields__
        return DriveState(**{k: type(keys[k].default)(d[k]) for k in keys if k in d})

    @property
    def mode_name(self) -> str:
        return {0: "eco", 1: "all_purpose", 2: "sport", 3: "off_road", 4: "off_road", 5: "autonomy"}.get(self.drive_mode, "unknown")



@dataclass
class RegenSignals:
    """Regen limits, friction braking and stability interventions from the harness bus (observe-only; the bus is unconfirmed, the snapshot may be
    absent). Messages per opendbc rivian_primary_actuator.dbc: VDM_Torque_Front/Rear 0x211/0x212, ESP_TorqueLimit_Front/Rear 0x1B0/0x1C0,
    ESP_Status 0x208, VDM_AdasSts 0x162, VDM_CGM_GW 0x180. Torque units per the DBC; whether they are axle or motor torque is unconfirmed."""
    vdm_min_front_nm: float = 0.0      # VDM_Torque_Front_Min
    vdm_min_rear_nm: float = 0.0       # VDM_Torque_Rear_Min
    vdm_min_valid: int = 0             # both VDM_Torque_*_MinQ valid
    esp_min_front_nm: float = 0.0      # ESP_Torque_Front_Min: "ESP regen torque limit per axle"
    esp_min_rear_nm: float = 0.0       # ESP_Torque_Rear_Min
    esp_min_valid: int = 0             # both ESP_Torque_*_MinQ valid
    esp_brake_trq_nm: float = 0.0      # ESP_BrkTrq (<= 0): friction brake torque
    abs_active: int = 0                # ESP_Abs_Active
    esp_active: int = 0                # ESP_Esp_Active (stability control intervening)
    dtc_active: int = 0                # ESP_Dtc_Active (drag torque control)
    tsm_active: int = 0                # ESP_Tsm_Active (trailer sway mitigation)
    adas_decel_limit: float = 0.0      # VDM_AdasDecelLimit, m/s^2
    trailer: int = 0                   # CGM_TrailerPresent: 1 present (3 invalid -> 0)
    since_ignition_s: float = -1.0     # CGM_TimeSinceLastIgnitionOn; -1 unknown

    @staticmethod
    def from_dict(d: dict | None) -> "RegenSignals | None":
        if not d:
            return None
        keys = RegenSignals.__dataclass_fields__
        return RegenSignals(**{k: type(keys[k].default)(d[k]) for k in keys if k in d})

    def block_reasons(self) -> tuple[str, ...]:
        """Interventions during which a regen-shaped slowdown must not run (grip or stability is the limit, not energy)."""
        return tuple(n for n, on in (("abs", self.abs_active), ("esp", self.esp_active), ("dtc", self.dtc_active), ("tsm", self.tsm_active)) if on)


def wheel_slip(c: "ChassisState | None", v: float, margin_ms: float = 1.0, frac: float = 0.05) -> bool:
    """Same-side front/rear wheel speeds differ more than a turn explains (ChassisCheck's WHEEL_SLIP condition, without the persistence)."""
    if c is None or v <= 5.0:
        return False
    return max(abs(c.wheel_fl - c.wheel_rl), abs(c.wheel_fr - c.wheel_rr)) > margin_ms + frac * v


@dataclass
class ChassisState:
    """IMU, wheel speeds (m/s) and brake pressures that the Rivian DBC defines on the primary CAN and openpilot does not read."""
    imu_ok: int = 1              # 0 if any IMU status says Fail / not available
    yaw_rate_dps: float = 0.0    # RCM_IMU_Yaw
    lat_accel: float = 0.0       # RCM_IMU_LatAcc, m/s^2
    long_accel: float = 0.0      # RCM_IMU_LongAcc_Sig
    heave_accel: float = 0.0
    roll_rate_dps: float = 0.0
    wheel_fl: float = 0.0
    wheel_fr: float = 0.0
    wheel_rl: float = 0.0
    wheel_rr: float = 0.0
    brake_master_bar: float = 0.0
    brake_lf: float = 0.0
    brake_lr: float = 0.0
    brake_rf: float = 0.0
    brake_rr: float = 0.0

    @staticmethod
    def from_dict(d: dict | None) -> "ChassisState | None":
        if not d:
            return None
        keys = ChassisState.__dataclass_fields__
        return ChassisState(**{k: type(keys[k].default)(d[k]) for k in keys if k in d})


class ChassisCheck:
    """Plausibility checks between independent vehicle sensors (shadow mode, observe-only).

    * ``IMU_FAULT``: the IMU reports a fault or no data.
    * ``WHEEL_SLIP``: left-front vs left-rear (or right) wheel speeds differ more than a turn can explain: wheel spin, lock-up, a
      failing wheel sensor. Same-side wheels follow the same arc, so the check needs no steering input.
    * ``YAW_CURVATURE_MISMATCH``: |IMU yaw rate / speed| vs |curvature from the steering angle|. A persistent gap means the steering
      sensor, the IMU or the car's tyre/steering state is off. Compared by magnitude: the DBC yaw sign is unconfirmed on the truck.
    * ``BRAKE_PRESSURE_NO_PEDAL``: hydraulic pressure while the pedal is not pressed (the system, or the stock AEB, is braking):
      recorded for the learning service so that braking it caused is never mistaken for the driver's.
    """

    def __init__(self, persist: dict | None = None, slip_margin_ms: float = 1.0, slip_frac: float = 0.05,
                 yaw_tol: float = 0.004, min_speed: float = 8.0, brake_bar: float = 8.0):
        self.persist = {"IMU_FAULT": 10, "WHEEL_SLIP": 10, "YAW_CURVATURE_MISMATCH": 40, "BRAKE_PRESSURE_NO_PEDAL": 6, **(persist or {})}
        self.slip_margin, self.slip_frac, self.yaw_tol, self.min_speed, self.brake_bar = slip_margin_ms, slip_frac, yaw_tol, min_speed, brake_bar
        self._run = dict.fromkeys(CHASSIS_KINDS, 0)
        self._active = dict.fromkeys(CHASSIS_KINDS, False)
        self.totals = dict.fromkeys(CHASSIS_KINDS, 0)
        self.frames = 0

    def _conditions(self, c: ChassisState, v_ego: float | None, curvature: float | None, brake_pressed: bool) -> dict[str, dict]:
        out: dict[str, dict] = {}
        if not c.imu_ok:
            out["IMU_FAULT"] = {"imu_ok": 0}
        v = v_ego if v_ego is not None else 0.0
        if wheel_slip(c, v, self.slip_margin, self.slip_frac):
            lim = self.slip_margin + self.slip_frac * v
            d = max(abs(c.wheel_fl - c.wheel_rl), abs(c.wheel_fr - c.wheel_rr))
            out["WHEEL_SLIP"] = {"max_side_diff_ms": round(d, 2), "limit_ms": round(lim, 2), "v_ego": round(v, 2)}
        if c.imu_ok and v > self.min_speed and curvature is not None:
            k_imu = abs(c.yaw_rate_dps) * 0.017453292519943295 / v
            if abs(k_imu - abs(curvature)) > self.yaw_tol:
                out["YAW_CURVATURE_MISMATCH"] = {"imu_curvature": round(k_imu, 5), "steering_curvature": round(abs(curvature), 5)}
        if c.brake_master_bar > self.brake_bar and not brake_pressed:
            out["BRAKE_PRESSURE_NO_PEDAL"] = {"master_bar": round(c.brake_master_bar, 1)}
        return out

    def update(self, c: ChassisState | None, v_ego: float | None = None, curvature: float | None = None,
               brake_pressed: bool = False) -> list[Finding]:
        if c is None:  # stale/unavailable: no verdict
            self._run = dict.fromkeys(CHASSIS_KINDS, 0)
            self._active = dict.fromkeys(CHASSIS_KINDS, False)
            return []
        self.frames += 1
        cond = self._conditions(c, v_ego, curvature, brake_pressed)
        found: list[Finding] = []
        for k in CHASSIS_KINDS:
            if k in cond:
                self._run[k] += 1
                if self._run[k] >= self.persist[k] and not self._active[k]:
                    self._active[k] = True
                    self.totals[k] += 1
                    found.append(Finding(k, cond[k]))
            else:
                self._run[k] = 0
                self._active[k] = False
        return found

    def summary(self) -> dict:
        s = {"chassis_frames": self.frames}
        s.update({f"findings_{k.lower()}": v for k, v in self.totals.items()})
        return s
