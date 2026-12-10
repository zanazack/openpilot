"""Comma-side health gate for the X9 link (shipped to the comma four; standard library only).

Before modeld attaches to the X9 it asks LinkGuard. The guard:

* finds the USB-Ethernet adapter by its kernel driver. The LTE modem (Quectel, USB vendor 2c7c), usb*/rndis* gadgets,
  cdc_ether, Wi-Fi and rmnet are never chosen. INTEL_NODE_IFACE forces a name.
* repairs the adapter when 192.168.77.1 is missing (NetworkManager unmanaged, link up, address), at most every REPAIR_EVERY_S.
  NetworkManager dropped the address on 2026-12-09 and nothing put it back until openpilot restarted.
* attaches only after HEALTHY_NEEDED healthy checks in a row: carrier, >= INTEL_NODE_MIN_LINK_MBPS (default 1000), the address,
  and a TCP connect to the node within MAX_CONNECT_MS. A 100 Mb/s link cannot carry a 393 KB frame inside the 40 ms deadline
  (31 ms on the wire before ~24 ms of X9 compute), so attaching on one only produces the 15 s attach / fall back cycle.
* backs off after each fallback: 1, 2, 4 ... 30 s before the next attach. STABLE_RESET_S attached resets the backoff.

Only for a node on 192.168.77.0/24 (the cable). INTEL_NODE_LINK_GUARD=0 turns the guard off.
Nothing here touches vehicle control: a refused or delayed attach keeps the comma's own model driving.
"""
import os
import socket
import time
from collections.abc import Callable, Mapping

LINK_PREFIX = "192.168.77."   # the cable subnet, 192.168.77.0/24
COMMA_LINK_ADDR = "192.168.77.1/24"
GOOD_DRIVERS = ("r8152", "ax88179_178a", "cdc_ncm", "asix")   # USB-Ethernet chips; cdc_ether is left out (modems use it)
BAD_PREFIXES = ("usb", "rndis", "wwan", "rmnet", "wlan", "wlp", "lo", "dummy", "bond", "p2p")
MODEM_VENDORS = ("2c7c",)                                       # Quectel (the comma four's LTE modem)
REPAIR_EVERY_S = 5.0
HEALTHY_NEEDED = 3
MAX_CONNECT_MS = 5.0
BACKOFF_MIN_S = 1.0
BACKOFF_MAX_S = 30.0
STABLE_RESET_S = 60.0
SYSFS = "/sys/class/net"


def _read(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


def _usb_vendor(sysfs: str, name: str) -> str:
    """idVendor of the USB device behind an interface ('' when not USB). The interface dir's parent holds idVendor."""
    dev = os.path.realpath(os.path.join(sysfs, name, "device"))
    for d in (dev, os.path.dirname(dev)):
        v = _read(os.path.join(d, "idVendor"))
        if v:
            return v.lower()
    return ""


def _driver(sysfs: str, name: str) -> str:
    """Kernel driver bound to an interface ('' when none)."""
    drv = os.path.join(sysfs, name, "device", "driver")
    return os.path.basename(os.path.realpath(drv)) if os.path.exists(drv) else ""


def find_adapter(sysfs: str = SYSFS, environ: Mapping[str, str] | None = None) -> str:
    """The USB-Ethernet adapter's interface name, or '' when none is plugged in."""
    env = os.environ if environ is None else environ
    forced = (env.get("INTEL_NODE_IFACE") or "").strip()
    if forced:
        return forced if os.path.isdir(os.path.join(sysfs, forced)) else ""
    try:
        names = sorted(os.listdir(sysfs))
    except OSError:
        return ""
    for name in names:
        if name.startswith(BAD_PREFIXES):
            continue
        if _driver(sysfs, name) not in GOOD_DRIVERS:
            continue
        if _usb_vendor(sysfs, name) in MODEM_VENDORS:
            continue
        return name
    return ""


def link_speed(sysfs: str, name: str) -> tuple[bool, int]:
    """(carrier, Mb/s); speed -1 when unknown."""
    carrier = _read(os.path.join(sysfs, name, "carrier")) == "1"
    try:
        speed = int(_read(os.path.join(sysfs, name, "speed")) or -1)
    except ValueError:
        speed = -1
    return carrier, speed


def _run(cmd: list[str]) -> tuple[int, str]:
    import subprocess  # only when the guard runs (keeps the module-level imports to what the comma four's tests allow)
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
        return p.returncode, p.stdout
    except (OSError, subprocess.SubprocessError):
        return 1, ""


def has_addr(name: str, addr: str = COMMA_LINK_ADDR, run: Callable = _run) -> bool:
    rc, out = run(["ip", "-o", "-4", "addr", "show", "dev", name])
    return rc == 0 and f" {addr} " in f" {out} ".replace("\n", " ")


def repair(name: str, addr: str = COMMA_LINK_ADDR, run: Callable = _run) -> bool:
    """NetworkManager off the adapter, link up, address set. modeld is not root: sudo -n fails at once instead of prompting."""
    run(["sudo", "-n", "nmcli", "device", "set", name, "managed", "no"])
    up = run(["sudo", "-n", "ip", "link", "set", name, "up"])[0]
    ad = run(["sudo", "-n", "ip", "addr", "replace", addr, "dev", name])[0]
    return up == 0 and ad == 0


def connect_ms(host: str, port: int, timeout_s: float = 0.2) -> float:
    """TCP connect time to the node in ms, inf when it fails."""
    t0 = time.perf_counter()
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return (time.perf_counter() - t0) * 1e3
    except OSError:
        return float("inf")


def guard_applies(host: str, environ: Mapping[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    if env.get("INTEL_NODE_LINK_GUARD", "1") == "0":
        return False
    if not host.startswith(LINK_PREFIX):
        return False
    last = host[len(LINK_PREFIX):]
    return last.isdigit() and 0 <= int(last) <= 255


class LinkGuard:
    def __init__(self, host: str, port: int, environ: Mapping[str, str] | None = None, sysfs: str = SYSFS,
                 run: Callable = _run, probe: Callable[[str, int], float] = connect_ms, clock: Callable[[], float] = time.monotonic):
        env = os.environ if environ is None else environ
        self.host, self.port, self.env, self.sysfs = host, port, env, sysfs
        self.run, self.probe, self.clock = run, probe, clock
        self.active = guard_applies(host, env)
        try:
            self.min_mbps = int(env.get("INTEL_NODE_MIN_LINK_MBPS", "1000"))
        except ValueError:
            self.min_mbps = 1000
        self.healthy = 0
        self.level = 0                  # backoff exponent
        self.not_before = 0.0
        self.attached_at: float | None = None
        self._last_repair = -1e9
        self.reason = ""                # why the last check() failed, for the driver alert and the log

    def check(self) -> bool:
        """One health check; True once HEALTHY_NEEDED checks in a row passed and the backoff is over."""
        if not self.active:
            return True
        now = self.clock()
        ok, why = self._healthy(now)
        self.healthy = self.healthy + 1 if ok else 0
        self.reason = "" if ok else why
        if not ok:
            return False
        if self.healthy < HEALTHY_NEEDED:
            self.reason = f"checking link ({self.healthy}/{HEALTHY_NEEDED})"
            return False
        if now < self.not_before:
            self.reason = f"retry in {self.not_before - now:.0f} s"
            return False
        return True

    def _healthy(self, now: float) -> tuple[bool, str]:
        name = find_adapter(self.sysfs, self.env)
        if not name:
            return False, "no USB Ethernet adapter"
        carrier, speed = link_speed(self.sysfs, name)
        if not carrier:
            return False, f"{name}: no cable"
        if speed < self.min_mbps:
            return False, f"{name}: {speed} Mb/s (needs {self.min_mbps})"
        if not has_addr(name, run=self.run):
            if now - self._last_repair >= REPAIR_EVERY_S:
                self._last_repair = now
                repair(name, run=self.run)
            return False, f"{name}: no 192.168.77.1"
        ms = self.probe(self.host, self.port)
        if ms > MAX_CONNECT_MS:
            return False, "node not answering" if ms == float("inf") else f"node connect {ms:.1f} ms"
        return True, ""

    def attached(self) -> None:
        self.attached_at = self.clock()

    def fallback(self) -> float:
        """After a fallback: the wait before the next attach (s). STABLE_RESET_S attached before it resets the backoff."""
        now = self.clock()
        if self.attached_at is not None and now - self.attached_at >= STABLE_RESET_S:
            self.level = 0
        self.attached_at = None
        wait = min(BACKOFF_MIN_S * 2 ** self.level, BACKOFF_MAX_S)
        self.level += 1
        self.not_before = now + wait
        self.healthy = 0
        return wait
