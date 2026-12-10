#!/usr/bin/env python3
"""Read-only CAN capture on the comma four (nothing is ever transmitted).

    python scripts/comma_can_capture.py capture.csv --seconds 120

Writes ``t_ns,bus,addr,hexdata`` lines for every frame openpilot's ``can`` socket delivers (all buses the harness exposes).
Copy the file to the laptop and analyse it:  intel-chestnut can-discover capture.csv --dbc <opendbc>/opendbc/dbc/rivian_*.dbc
Run it while openpilot is running (it only subscribes to the existing ``can`` stream). Capture protocols: docs/CAN_DISCOVERY.md.
"""
import argparse
import time

import openpilot.cereal.messaging as messaging


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("out")
  ap.add_argument("--seconds", type=float, default=60.0)
  args = ap.parse_args()
  sock = messaging.sub_sock("can", timeout=100)
  end = time.monotonic() + args.seconds
  n = 0
  with open(args.out, "w") as f:
    f.write("# t_ns,bus,addr,hexdata\n")
    while time.monotonic() < end:
      for raw in messaging.drain_sock_raw(sock, wait_for_one=True):
        evt = messaging.log_from_bytes(raw)
        for c in evt.can:
          f.write(f"{evt.logMonoTime},{c.src},{c.address},{bytes(c.dat).hex()}\n")
          n += 1
  print(f"wrote {n} frames to {args.out}")


if __name__ == "__main__":
  main()
