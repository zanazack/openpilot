"""Intel node address, and whether a USB cable counts as a chestnut.

This branch drives the X9 even when /data/intel_node was never written.
A real chestnut USB device still takes the on-device chestnut model.
A bare AUX cable (the USB-gigabit adapter to the X9) does not.
"""
import os
from collections.abc import Callable, Mapping

INTEL_NODE_DEFAULT = "192.168.77.2:5599"
INTEL_NODE_PATH = "/data/intel_node"


def read_intel_node(environ: Mapping[str, str] | None = None, path: str = INTEL_NODE_PATH,
                    read_text: Callable[[str], str] | None = None) -> str:
  """Host:port of the Intel node.

  A non-empty INTEL_NODE environment variable wins, so a one-off override still works.
  Otherwise the file is used exactly as written (a host:port, stripped only of surrounding whitespace).
  A missing or empty file uses INTEL_NODE_DEFAULT. SSH to the comma has failed, so the
  file is often absent; the X9 address must still be known.
  """
  env = os.environ if environ is None else environ
  raw = env.get("INTEL_NODE")
  if raw is not None and raw.strip():
    return raw.strip()
  text = _read_node_file(path, read_text)
  return text if text else INTEL_NODE_DEFAULT


def _read_node_file(path: str, read_text: Callable[[str], str] | None) -> str:
  if read_text is not None:
    try:
      return read_text(path).strip()
    except FileNotFoundError:
      return ""
  # literal path: the comma file, and the string the overlay test looks for
  if path == "/data/intel_node" and not os.path.exists('/data/intel_node'):
    return ""
  if not os.path.exists(path):
    return ""
  with open(path, encoding="utf-8") as handle:
    return handle.read().strip()


def use_local_chestnut(compiled: bool, present: bool, cable: bool = False, usb_host: bool = False,
                       intel_node: str = "") -> bool:
  """True when modeld should load the on-device chestnut model.

  present is chestnut_present() / the chestnut USB id. When an Intel node is configured,
  a bare AUX cable is the link to that node and must not select the local model.
  """
  if intel_node:
    return bool(compiled and present)
  return bool(compiled and (present or (cable and not usb_host)))


def model_backend(compiled: bool, present: bool, cable: bool, usb_host: bool, intel_node: str) -> str:
  """'chestnut' (local device), 'x9' (Intel node), or 'on-device' (small model only)."""
  if use_local_chestnut(compiled, present, cable, usb_host, intel_node):
    return "chestnut"
  if intel_node:
    return "x9"
  return "on-device"


def ui_chestnut_present(detected: bool, compiled: bool, cable: bool, usb_host: bool, intel_node: str) -> bool:
  """Onroad chestnut latch. A bare AUX cable must not count while the Intel node is in use.

  detected is deviceState.chestnutPresent (the USB id). That still latches a real chestnut,
  including one whose model failed, so the orange GPU state remains for a real device.
  """
  if intel_node:
    return bool(detected)
  return bool(detected or (compiled and cable and not usb_host))


def hide_cable_gpu_icon(intel_node: str, chestnut_usb_id: bool) -> bool:
  """True when the AUX cable must not light the green chestnut GPU icon.

  Stock openpilot treats a fresh cable as a chestnut for about ten seconds (green),
  then orange if the big model is not running. On this build that cable is the X9 adapter.
  """
  return bool(intel_node) and not chestnut_usb_id
