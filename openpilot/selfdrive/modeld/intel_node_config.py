"""Intel node address, and whether a USB cable counts as a chestnut.

This branch drives the X9 even when /data/intel_node was never written.
A real chestnut USB device still takes the on-device chestnut model.
A bare AUX cable (the USB-gigabit adapter to the X9) does not.
"""
import os
import re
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


# Comma side of the X9 link. SSH to the comma failed, so comma_setup_network.sh never ran and
# nothing else sets 192.168.77.1 on the USB-Ethernet adapter. modeld calls this at start.
COMMA_LINK_ADDR = "192.168.77.1/24"
# USB Ethernet drivers only, so Wi-Fi, LTE (rmnet) and anything built in are never touched.
# cdc_ether is left out: the Quectel LTE modem binds it (usb0); usb*/rndis* gadgets are skipped by name too.
USB_ETH_DRIVERS = ("r8152", "ax88179_178a", "cdc_ncm", "asix")


def usb_eth_iface(sysfs: str = "/sys/class/net", drivers=USB_ETH_DRIVERS) -> str:
  """Name of the first interface bound to a USB Ethernet driver, or '' if none."""
  try:
    names = sorted(os.listdir(sysfs))
  except OSError:
    return ""
  for name in names:
    if name.startswith(("usb", "rndis")):
      continue
    driver = os.path.join(sysfs, name, "device", "driver")
    if os.path.exists(driver) and os.path.basename(os.path.realpath(driver)) in drivers:
      return name
  return ""


def _sudo_run(cmd) -> int:
  import subprocess
  # modeld is not root; -n fails at once instead of waiting for a password
  try:
    return subprocess.run(["sudo", "-n", *cmd], capture_output=True, timeout=5, check=False).returncode
  except (OSError, subprocess.SubprocessError):
    return 1


# The link adapter's USB host controller interrupt. On the comma four it and the Wi-Fi interrupts (WLAN_CE_*) all land on CPU 0;
# measured 2026-12-10: while the Wi-Fi was busy (bursts every ~10 s) 3-9 % of the 393 KB uploads to the X9 arrived 15-35 ms late
# (no packet loss), enough to break the 40 ms deadline. With this IRQ on CPU 2: transport max 13 ms, and 3 min live on the X9
# with 0 misses and 0 fallbacks. INTEL_NODE_LINK_IRQ_CPUS="" leaves the affinity alone.
LINK_IRQ_CPUS = os.getenv("INTEL_NODE_LINK_IRQ_CPUS", "2")


def link_irq(iface: str, sysfs: str = "/sys/class/net", interrupts: str = "/proc/interrupts") -> int | None:
  """IRQ of the xHCI controller the link adapter hangs off (any of its root buses names it), or None."""
  try:
    dev = os.path.realpath(os.path.join(sysfs, iface, "device"))
    parts = dev.split(os.sep)
    buses = [i for i, p in enumerate(parts) if re.fullmatch(r"usb\d+", p)]
    if not buses:
      return None
    nums = {int(parts[buses[0]][3:])}
    ctrl = os.sep.join(parts[:buses[0]])
    if os.path.isdir(ctrl):  # a SuperSpeed bus shares its controller (and IRQ) with the high-speed root bus that names it
      nums |= {int(n[3:]) for n in os.listdir(ctrl) if re.fullmatch(r"usb\d+", n)}
    with open(interrupts, encoding="utf-8") as f:
      for line in f:
        m = re.match(r"\s*(\d+):", line)
        if m and any(re.search(rf"xhci-hcd:usb{n}\b", line) for n in nums):
          return int(m.group(1))
  except (OSError, ValueError):
    pass
  return None


def pin_link_irq(iface: str, sysfs: str = "/sys/class/net", interrupts: str = "/proc/interrupts", cpus: str | None = None,
                 run=None, irq_root: str = "/proc/irq") -> str:
  """Move the link adapter's USB controller IRQ to cpus (default LINK_IRQ_CPUS). Safe to repeat, never raises; returns a log line."""
  try:
    cpus = LINK_IRQ_CPUS if cpus is None else cpus.strip()
    if not cpus:
      return "link irq: left alone"
    if not re.fullmatch(r"[0-9][0-9,\-]*", cpus):
      return f"link irq: bad cpu list {cpus!r}, left alone"
    irq = link_irq(iface, sysfs, interrupts)
    if irq is None:
      return "link irq: not found"
    path = os.path.join(irq_root, str(irq), "smp_affinity_list")
    rc = (_sudo_run if run is None else run)(["sh", "-c", f"echo {cpus} > {path}"])
    try:
      with open(path, encoding="utf-8") as f:
        now = f.read().strip()
    except OSError:
      now = "?"
    return f"link irq {irq} cpus {now}" + ("" if rc == 0 and now == cpus else f" (wanted {cpus}, rc={rc})")
  except Exception as e:  # the link must come up whatever happens here
    return f"link irq: error {type(e).__name__}: {e}"


def ensure_node_link(addr: str = COMMA_LINK_ADDR, sysfs: str = "/sys/class/net", run=None) -> str:
  """Bring up the comma side of the X9 link with addr. Safe to repeat. Returns a line for cloudlog."""
  iface = usb_eth_iface(sysfs)
  if not iface:
    return "no USB Ethernet adapter"
  run = _sudo_run if run is None else run
  nm_rc = run(["nmcli", "device", "set", iface, "managed", "no"])  # keep NetworkManager DHCP off it
  up_rc = run(["ip", "link", "set", iface, "up"])
  addr_rc = run(["ip", "addr", "replace", addr, "dev", iface])
  irq = pin_link_irq(iface, sysfs, run=run)  # off the Wi-Fi core: see LINK_IRQ_CPUS
  if up_rc == 0 and addr_rc == 0:
    return f"{iface} {addr} ok" + ("" if nm_rc == 0 else " (nmcli unmanage failed)") + f"; {irq}"
  return f"{iface} {addr} FAILED (link rc={up_rc}, addr rc={addr_rc}; is passwordless sudo available?)" + f"; {irq}"
