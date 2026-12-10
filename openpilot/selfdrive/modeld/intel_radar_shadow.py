#!/usr/bin/env python3
"""Rivian sensor shadow + data engine (observes only; publishes nothing to controls).

Run on the comma four (e.g. in a tmux window) next to openpilot:

    python -m openpilot.selfdrive.modeld.intel_radar_shadow            # INTEL_NODE=host:port or /data/intel_node picks the node

Read-only. It decodes, with its own parsers (the real ``CarParams`` is untouched, so ``radarUnavailable`` stays True):
  * Mando front-radar tracks (``RADAR_TRACK_0x500..0x51f``)
  * Rivian's own perception outputs: ACM_AebRequest (FCW/AEB level, FailInfo), ACM_lkaHbaCmd (lane recognition), ACM_tsrCmd
    (speed-limit sign), BSM_BlindSpotIndicator (left/right)
and compares them with the model every frame (radar vs lead, stock warnings vs lead, lane recognition, blind spot vs lane change).
Every 50 ms it also sends a snapshot (radar, Rivian outputs, car/driver signals, parsed model outputs) to the node over UDP; the node
stores it with the model outputs for the learning service (driver takeovers, style, adapters) and the cross-checks show on the monitor.
"""
import json
import os
import socket
import struct
import time
from types import SimpleNamespace

import openpilot.cereal.messaging as messaging
try:
  from openpilot.cereal.services import SERVICE_LIST
except ImportError:  # older layouts
  from cereal.services import SERVICE_LIST
from opendbc.can import CANParser
from opendbc.car.car_helpers import interfaces
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.pandad import can_capnp_to_list

from intel_chestnut.crosscheck import CrossCheck, LeadEstimate, RadarPoint
from intel_chestnut.rivian_sensors import (ChassisCheck, ChassisState, DriveState, LaneInfo, RegenSignals, StockPerception,
                                           StockPerceptionCheck)

MAGIC, STATS_TYPE = b"ICN1", 8
HEADER = struct.Struct("<4sBBHIQI")
SNAPSHOT_PERIOD_S = 0.05


def send_udp(sock: socket.socket, addr: tuple[str, int], report: dict) -> None:
  payload = json.dumps(report, separators=(",", ":")).encode()
  try:
    sock.sendto(HEADER.pack(MAGIC, STATS_TYPE, 0, 0, 0, 0, len(payload)) + payload, addr)
  except OSError:
    pass


def make_stock_parsers():
  """ACM outputs are read on bus 2. Blind-spot ``0x350`` is in the park-assist DBC, which the shipping Rivian port does not map, so it is searched and ignored until a frame is actually seen."""
  acm = CANParser("rivian_primary_actuator", [("ACM_AebRequest", 50), ("ACM_lkaHbaCmd", 50), ("ACM_tsrCmd", 10)], 2)
  bsm = [CANParser("rivian_park_assist_can", [("BSM_BlindSpotIndicator", 20)], bus) for bus in (0, 1, 2)]
  return acm, bsm


CHASSIS_MSGS = [("RCM_IMU_LatAccYaw", 0), ("RCM_IMU_LongAcc", 0), ("RCM_IMU_HeaveRoll", 0), ("ESP_WSpeed_Front", 0),
                ("ESP_WSpeed_Rear", 0), ("ESP_Brake_Pressure", 0)]
KPH_TO_MS = 1 / 3.6


def make_chassis_parsers() -> list[CANParser]:
  """IMU, wheel speeds and brake pressures are in the Rivian DBC but not read by openpilot. The bus is unconfirmed: try 0-2."""
  return [CANParser("rivian_primary_actuator", CHASSIS_MSGS, bus) for bus in (0, 1, 2)]


DRIVE_MSGS = [("VDM_Torque_Front", 0), ("VDM_Torque_Rear", 0), ("VDM_PropStatus", 0), ("VDM_ModSw_DrvModPosSts_GW", 0), ("VDM_EcasStatus", 0), ("BCM_Status", 0)]


def make_drive_parsers() -> list[CANParser]:
  """Powertrain/suspension signals for the efficiency features (observe-only); the bus is unconfirmed, like the chassis ones."""
  return [CANParser("rivian_primary_actuator", DRIVE_MSGS, bus) for bus in (0, 1, 2)]


def read_drive(parsers: list[CANParser]) -> DriveState | None:
  for p in parsers:
    t_f, t_r, pr = p.vl["VDM_Torque_Front"], p.vl["VDM_Torque_Rear"], p.vl["VDM_PropStatus"]
    if not (t_f["VDM_OutputTorqueFront"] or t_r["VDM_OutputTorqueRear"] or pr["VDM_VehicleSpeed"]):
      continue
    dm, ec, bc = p.vl["VDM_ModSw_DrvModPosSts_GW"], p.vl["VDM_EcasStatus"], p.vl["BCM_Status"]
    heights = [float(ec[k]) for k in ("VDM_EcasHeightFL", "VDM_EcasHeightFR", "VDM_EcasHeightRL", "VDM_EcasHeightRR")]
    return DriveState(float(t_f["VDM_OutputTorqueFront"]), float(t_r["VDM_OutputTorqueRear"]), float(pr["VDM_AcceleratorPedalPosition"]),
                      int(dm["VDM_AchDriveMode"]), int(dm["VDM_AchDriveModeAirSuspension"]), sum(heights) / 4.0, float(bc["BCM_AmbientAirTemperature"]))
  return None


def read_chassis(parsers: list[CANParser]) -> ChassisState | None:
  """First parser that has seen the IMU messages; None if none has (then no verdict is made)."""
  for p in parsers:
    la = p.vl["RCM_IMU_LatAccYaw"]
    if not (la["RCM_IMU_LatAcc"] or la["RCM_IMU_Yaw"] or p.vl["RCM_IMU_LongAcc"]["RCM_IMU_LongAcc_Sig"]):
      continue
    lo, hr, wf, wr, bp = p.vl["RCM_IMU_LongAcc"], p.vl["RCM_IMU_HeaveRoll"], p.vl["ESP_WSpeed_Front"], p.vl["ESP_WSpeed_Rear"], p.vl["ESP_Brake_Pressure"]
    ok = (la["RCM_IMU_LatAcc_Stat_SensAvail"] and la["RCM_IMU_Yaw_Stat_SensAvail"] and lo["RCM_IMU_LongAcc_Stat_SensAvail"]
          and not (la["RCM_IMU_LatAcc_Stat_Fail"] or la["RCM_IMU_Yaw_Stat_Fail"] or lo["RCM_IMU_LongAcc_Stat_Fail"]))
    return ChassisState(int(bool(ok)), float(la["RCM_IMU_Yaw"]), float(la["RCM_IMU_LatAcc"]), float(lo["RCM_IMU_LongAcc_Sig"]),
                        float(hr["RCM_IMU_Heave"]), float(hr["RCM_IMU_Roll"]),
                        float(wf["ESP_Wheel_Speed_Left_Front"]) * KPH_TO_MS, float(wf["ESP_Wheel_Speed_Right_Front"]) * KPH_TO_MS,
                        float(wr["ESP_Wheel_Speed_Left_Rear"]) * KPH_TO_MS, float(wr["ESP_Wheel_Speed_Right_Rear"]) * KPH_TO_MS,
                        float(bp["ESP_MasterCyl_Pressure"]), float(bp["ESP_BrakePressure_LF"]), float(bp["ESP_BrakePressure_LR"]),
                        float(bp["ESP_BrakePressure_RF"]), float(bp["ESP_BrakePressure_RR"]))
  return None


def read_stock(acm: CANParser, bsm: list[CANParser]) -> StockPerception:
  a, lka, tsr = acm.vl["ACM_AebRequest"], acm.vl["ACM_lkaHbaCmd"], acm.vl["ACM_tsrCmd"]
  left = right = 0
  for p in bsm:
    if p.seen_valid("BSM_BlindSpotIndicator") if hasattr(p, "seen_valid") else p.can_valid:
      m = p.vl["BSM_BlindSpotIndicator"]
      left, right = int(m["BSM_BlindSpotIndicator_Left"]), int(m["BSM_BlindSpotIndicator_Right"])
      break
  return StockPerception(int(a["ACM_WarnLevel"]), int(a["ACM_DbsLevel"]), int(a["ACM_StopRequest"]), float(a["ACM_DecelRequest"]),
                         int(a["ACM_OnOffStatus"]), int(a["ACM_FailInfo"]), int(lka["ACM_lkaLaneRecogState"]),
                         int(tsr["ACM_tsrSpdDisClsMain"]), left, right)


def read_gps(sm, service: str | None) -> dict | None:
  """Position fix for the node's route matcher (observe-only). None when there is no valid fix."""
  if not service or not sm.seen.get(service, False):
    return None
  g = sm[service]
  if not getattr(g, "hasFix", True) or float(getattr(g, "horizontalAccuracy", 0.0)) > 30.0:
    return None
  return {"lat": float(g.latitude), "lon": float(g.longitude), "bearing_deg": float(g.bearingDeg), "speed": float(g.speed),
          "alt": float(g.altitude), "acc_m": float(getattr(g, "horizontalAccuracy", 0.0)), "t": float(g.unixTimestampMillis) / 1000.0}


REGEN_MSGS = [("VDM_Torque_Front", 0), ("VDM_Torque_Rear", 0), ("ESP_TorqueLimit_Front", 0), ("ESP_TorqueLimit_Rear", 0), ("ESP_Status", 0),
              ("VDM_AdasSts", 0), ("VDM_CGM_GW", 0)]


def make_regen_parsers() -> list[CANParser]:
  """Regen limits, friction brake torque and ESP/ABS interventions for the regen planner (observe-only); bus unconfirmed, like the others."""
  return [CANParser("rivian_primary_actuator", REGEN_MSGS, bus) for bus in (0, 1, 2)]


def read_regen(parsers: list[CANParser]) -> RegenSignals | None:
  """First parser that has seen ESP_Status or the ESP torque limits; None if none has (the planner then keeps its assumed limits)."""
  for p in parsers:
    es, ef, er = p.vl["ESP_Status"], p.vl["ESP_TorqueLimit_Front"], p.vl["ESP_TorqueLimit_Rear"]
    if not (es["ESP_BrkTrq"] or ef["ESP_Torque_Front_MinQ"] or er["ESP_Torque_Rear_MinQ"] or es["ESP_Abs_Active"]):
      continue
    vf, vr, ad, cg = p.vl["VDM_Torque_Front"], p.vl["VDM_Torque_Rear"], p.vl["VDM_AdasSts"], p.vl["VDM_CGM_GW"]
    return RegenSignals(float(vf["VDM_Torque_Front_Min"]), float(vr["VDM_Torque_Rear_Min"]),
                        int(bool(vf["VDM_Torque_Front_MinQ"] and vr["VDM_Torque_Rear_MinQ"])),
                        float(ef["ESP_Torque_Front_Min"]), float(er["ESP_Torque_Rear_Min"]),
                        int(bool(ef["ESP_Torque_Front_MinQ"] and er["ESP_Torque_Rear_MinQ"])),
                        float(es["ESP_BrkTrq"]), int(es["ESP_Abs_Active"]), int(es["ESP_Esp_Active"]), int(es["ESP_Dtc_Active"]),
                        int(es["ESP_Tsm_Active"]), float(ad["VDM_AdasDecelLimit"]), int(int(cg["CGM_TrailerPresent"]) == 1),
                        float(cg["CGM_TimeSinceLastIgnitionOn"]))
  return None


def main():
  node = os.getenv("INTEL_NODE") or (open("/data/intel_node").read().strip() if os.path.exists("/data/intel_node") else "")
  host, _, _ = node.rpartition(":")
  addr = (host or node or "127.0.0.1", int(os.getenv("INTEL_NODE_SENSOR_PORT", "5601")))
  params = Params()
  CP = messaging.log_from_bytes(params.get("CarParams", block=True), messaging.log.CarParams) if hasattr(messaging, "log") else None
  fingerprint = getattr(CP, "carFingerprint", None) or params.get("CarFingerprint", encoding="utf8")
  if not str(fingerprint).upper().startswith("RIVIAN"):
    cloudlog.warning(f"intel_radar_shadow: not a Rivian ({fingerprint}); exiting")
    return
  ri = interfaces[fingerprint].RadarInterface(SimpleNamespace(radarUnavailable=False, carFingerprint=fingerprint))
  acm, bsm = make_stock_parsers()
  chassis_parsers = make_chassis_parsers()
  drive_parsers = make_drive_parsers()
  regen_parsers = make_regen_parsers()

  can_sock = messaging.sub_sock("can", timeout=100)
  gps_service = next((n for n in ("gpsLocation", "gpsLocationExternal") if n in SERVICE_LIST), None)   # name differs between releases
  sm = messaging.SubMaster(["modelV2", "carState", "carControl", "controlsState"] + ([gps_service] if gps_service else []))
  radar_check, stock_check = CrossCheck(), StockPerceptionCheck(tsr_units=os.getenv("INTEL_TSR_UNITS", "mph"))
  chassis_check = ChassisCheck()
  udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
  last_report = last_snapshot = 0.0
  points: list[RadarPoint] | None = None
  cloudlog.warning(f"intel_radar_shadow: reporting to {addr}")

  while True:
    raw = messaging.drain_sock_raw(can_sock, wait_for_one=True)
    can_list = can_capnp_to_list(raw)
    acm.update(can_list)
    for p in bsm:
      p.update(can_list)
    for p in chassis_parsers:
      p.update(can_list)
    for p in drive_parsers:
      p.update(can_list)
    for p in regen_parsers:
      p.update(can_list)
    rd = ri.update(can_list)
    if rd is not None:
      points = None if rd.errors.canError else [RadarPoint(p.dRel, p.yRel, p.vRel) for p in rd.points]
    sm.update(0)
    if not sm.seen["modelV2"] or not sm.seen["carState"]:
      continue
    m, cs, cc = sm["modelV2"], sm["carState"], sm["carControl"]
    lead = m.leadsV3[0]
    est = LeadEstimate(prob=float(lead.prob), x=float(lead.x[0]), y=float(lead.y[0]), v=float(lead.v[0]))
    lane = LaneInfo(float(m.laneLineProbs[1]), float(m.laneLineProbs[2]), int(m.meta.laneChangeDirection.raw)
                    if hasattr(m.meta.laneChangeDirection, "raw") else int(m.meta.laneChangeDirection),
                    int(m.meta.laneChangeState.raw) if hasattr(m.meta.laneChangeState, "raw") else int(m.meta.laneChangeState))
    stock = read_stock(acm, bsm)
    chassis = read_chassis(chassis_parsers)
    now = time.monotonic()

    findings = [("radar", f) for f in radar_check.update(points, est)] + [("stock", f) for f in stock_check.update(stock, est, lane, float(cs.vEgo), bool(cc.latActive or cc.longActive), lane_trusted=not bool(cc.latActive))]
    findings += [("chassis", f) for f in chassis_check.update(chassis, float(cs.vEgo), float(sm["controlsState"].curvature), bool(cs.brakePressed))]
    for src, f in findings:
      cloudlog.warning(f"cross-check {f.kind}: {f.detail}")
      send_udp(udp, addr, {"source": {"radar": "radar_shadow", "stock": "stock_shadow", "chassis": "chassis_shadow"}[src],
                           "finding": {"kind": f.kind, **f.detail},
                           **{"radar": radar_check, "stock": stock_check, "chassis": chassis_check}[src].summary()})

    if now - last_snapshot >= SNAPSHOT_PERIOD_S:
      last_snapshot = now
      snap = {
        "radar": [[round(p.d_rel, 2), round(p.y_rel, 2), round(p.v_rel, 2)] for p in (points or [])][:32],
        "stock": {k: getattr(stock, k) for k in StockPerception.__dataclass_fields__},
        "chassis": {k: getattr(chassis, k) for k in ChassisState.__dataclass_fields__} if chassis else None,
        "car": {"v_ego": cs.vEgo, "a_ego": cs.aEgo, "steering_angle_deg": cs.steeringAngleDeg, "steering_torque": cs.steeringTorque,
                "brake_pressed": cs.brakePressed, "gas_pressed": cs.gasPressed, "curvature_actual": sm["controlsState"].curvature,
                "lat_active": cc.latActive, "long_active": cc.longActive, "left_blinker": cs.leftBlinker,
                "right_blinker": cs.rightBlinker, "cruise_set_speed": cs.cruiseState.speed},
        "gps": read_gps(sm, gps_service),
        "drive": (lambda d: {k: getattr(d, k) for k in DriveState.__dataclass_fields__} if d else None)(read_drive(drive_parsers)),
        "regen": (lambda d: {k: getattr(d, k) for k in RegenSignals.__dataclass_fields__} if d else None)(read_regen(regen_parsers)),
        "model": {"lead_x": est.x, "lead_prob": est.prob, "lead_v": est.v, "desired_curvature": m.action.desiredCurvature,
                  "desired_accel": m.action.desiredAcceleration, "lane_left_prob": lane.left_prob, "lane_right_prob": lane.right_prob,
                  "lane_change_dir": lane.change_direction, "lane_change_state": lane.change_state},
      }
      send_udp(udp, addr, {"source": "snapshot", "snapshot": snap})
    if now - last_report > 1.0:
      last_report = now
      send_udp(udp, addr, {"source": "radar_shadow", "radar_tracks": len(points or []), **radar_check.summary()})
      send_udp(udp, addr, {"source": "stock_shadow", **stock_check.summary()})
      send_udp(udp, addr, {"source": "chassis_shadow", "chassis_available": chassis is not None, **chassis_check.summary()})


if __name__ == "__main__":
  main()
