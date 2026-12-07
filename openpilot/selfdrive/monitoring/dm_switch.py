"""Driver monitoring actions for this supervised L2 test truck.

The one switch is the assignment below.
False: the driver camera code still runs, but comma does not raise
driver-distracted or driver-unresponsive events, does not lock the driver out,
and does not force a deceleration or nag because the driver looks away.
Other safety is unchanged (panda limits, gear and hold guard, speed cap,
parking gates, longitudinal control, traffic gates).

TURN DRIVER MONITORING BACK ON: set the next assignment to True.
"""

# TURN DRIVER MONITORING BACK ON: set this line to True.
DRIVER_MONITORING_ENABLED = False


def monitoring_actions_enabled():
  return bool(DRIVER_MONITORING_ENABLED)


def _level(alert_level):
  try:
    return int(alert_level)
  except (TypeError, ValueError):
    return 0


def monitoring_events(alert_level, vision, lockout, always_on_lockout):
  """Event names selfdrived should add for this driver-monitoring state.

  Empty while DRIVER_MONITORING_ENABLED is False, including lockout (tooDistracted)
  and every distracted / unresponsive level.
  """
  if not monitoring_actions_enabled():
    return []
  events = []
  if lockout or always_on_lockout:
    events.append("tooDistracted")
  names = {1: "driverDistracted1", 2: "driverDistracted2", 3: "driverDistracted3"} if vision else {
    1: "driverUnresponsive1", 2: "driverUnresponsive2", 3: "driverUnresponsive3"}
  name = names.get(_level(alert_level))
  if name:
    events.append(name)
  return events


def dm_force_decel(no_response_force_decel, soft_disabling):
  """Whether controlsd sets forceDecel.

  A no-response driver-monitoring deceleration is dropped when the switch is off.
  A soft disable from any other cause still decelerates.
  """
  if soft_disabling:
    return True
  return bool(no_response_force_decel) and monitoring_actions_enabled()


def published_actions(alert_level, lockout, always_on_lockout, no_response_force_decel):
  """Alert level, lockout, always-on lockout, and no-response deceleration to publish.

  All quiet when the switch is off, so a look-away cannot nag or slow the truck.
  """
  if monitoring_actions_enabled():
    return alert_level, bool(lockout), bool(always_on_lockout), bool(no_response_force_decel)
  return 0, False, False, False
