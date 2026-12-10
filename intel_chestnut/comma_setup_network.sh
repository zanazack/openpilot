#!/usr/bin/env bash
# Static point-to-point network between the comma four and the Intel node (run ON THE COMMA FOUR, as root).
# usage: comma_setup_network.sh [iface]    (default: auto-detect the USB Ethernet adapter)
# comma four = 192.168.77.1/24, node = 192.168.77.2/24. Idempotent. Verify persistence on your AGNOS build:
# /data is persistent, the rest of the root filesystem may be reset on update - call this from your launch wrapper.
# Runtime only: scripts/comma_provision.sh device also installs a persistent NetworkManager profile and /data/intel_node.
set -euo pipefail
IFACE="${1:-}"
if [ -z "$IFACE" ]; then
  # USB Ethernet adapters enumerate as eth*/enx*/usb* depending on kernel; skip loopback, wlan, rmnet (LTE), tun.
  IFACE="$(ls /sys/class/net | grep -Ev '^(lo|wlan|rmnet|tun|sit|dummy|ip6)' | head -n1 || true)"
fi
[ -n "$IFACE" ] || { echo "no USB Ethernet interface found: check 'lsusb' and 'dmesg | tail' (r8152 / ax88179 driver)" >&2; exit 1; }
ip link set "$IFACE" up
ip addr replace 192.168.77.1/24 dev "$IFACE"
echo "using $IFACE: $(ip -br addr show "$IFACE")"
ping -c 2 -W 1 192.168.77.2 >/dev/null && echo "node reachable" || echo "node not reachable yet (is it powered and configured?)"
