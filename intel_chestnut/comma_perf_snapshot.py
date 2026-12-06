#!/usr/bin/env python3
"""Observe-only snapshot of the comma four for docs/COMMA_FOUR_OPTIMISATION.md (measurement plan M-1..M-6).

Per openpilot process and thread: CPU % over the interval (100 = one core, as in openpilot's test_onroad.py budget), RSS, scheduling
policy, RT priority, last CPU and allowed CPUs. Per core: busy %, online, clock and governor. Thermal zones, GPU busy % and clock. The
USB network adapter: driver, link speed, MTU, packet and error deltas, and which CPU takes its interrupts. ``--bench`` also times the
client's per-frame CPU work on this CPU: CRC-32 of one INFER frame and the copy of two NV12 camera frames.

Run ON THE COMMA FOUR while onroad, e.g.  python3 comma_perf_snapshot.py --interval 30 --bench --out /data/c4_snapshot.json
Reads /proc and /sys only: no writes there, no signals, no network, no change to any process. Safe to run while driving.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import time
import zlib
from pathlib import Path

POLICY = {0: "OTHER", 1: "FIFO", 2: "RR", 3: "BATCH", 5: "IDLE", 6: "DEADLINE"}
INFER_FRAME_BYTES = 393_384  # warped-mode INFER frame: header, tensor bundle and CRC (docs/LATENCY_ACCURACY_PLAN.md section 5)
NIC_STATS = ("rx_packets", "tx_packets", "rx_bytes", "tx_bytes", "rx_errors", "tx_errors", "rx_dropped", "tx_dropped")
IRQ_NAMES = re.compile(r"xhci|dwc3|usb", re.I)


def _read(path: Path, default: str = "") -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return default


def parse_stat(text: str) -> dict:
    """/proc/<pid>/stat or /proc/<pid>/task/<tid>/stat. The name may contain spaces and parentheses: split at the last ')'."""
    head, _, rest = text.rpartition(")")
    f = rest.split()  # f[0] is field 3 (state)
    return {"comm": head.partition("(")[2], "ticks": int(f[11]) + int(f[12]), "threads": int(f[17]),
            "cpu": int(f[36]), "rt_priority": int(f[37]), "policy": POLICY.get(int(f[38]), f[38])}


def _status(root: Path, rel: str) -> dict:
    out = {}
    for line in _read(root / rel / "status").splitlines():
        k, _, v = line.partition(":")
        if k in ("Cpus_allowed_list", "VmRSS"):
            out[k] = v.strip()
    return out


def is_openpilot(cmdline: str) -> bool:
    return "openpilot" in cmdline or cmdline.startswith("./")


def collect(root: Path) -> dict:
    proc, sys_ = root / "proc", root / "sys"
    procs = {}
    for d in sorted(proc.glob("[0-9]*"), key=lambda p: int(p.name)):
        cmd = _read(d / "cmdline").replace("\x00", " ").strip()
        stat = _read(d / "stat")
        if not stat or not is_openpilot(cmd):
            continue
        threads = {t.name: parse_stat(s) for t in sorted((d / "task").glob("[0-9]*")) if (s := _read(t / "stat"))}
        procs[d.name] = {"cmdline": cmd, **parse_stat(stat), **_status(root, f"proc/{d.name}"), "task": threads}
    cores = {}
    for line in _read(proc / "stat").splitlines():
        if re.match(r"cpu\d+ ", line):
            name, *v = line.split()
            v = [int(x) for x in v]
            cores[name] = {"busy": sum(v) - v[3] - (v[4] if len(v) > 4 else 0), "total": sum(v)}
    for c in sorted((sys_ / "devices/system/cpu").glob("cpu[0-9]*")):
        cores.setdefault(c.name, {}).update({
            "online": _read(c / "online", "1") == "1", "cur_khz": _read(c / "cpufreq/scaling_cur_freq"),
            "max_khz": _read(c / "cpufreq/scaling_max_freq"), "governor": _read(c / "cpufreq/scaling_governor")})
    thermal = {}
    for z in sorted((sys_ / "class/thermal").glob("thermal_zone*")):
        t = _read(z / "temp")
        if t.lstrip("-").isdigit():
            thermal[_read(z / "type", z.name)] = int(t) / 1000.0
    gpu = {"busy": _read(sys_ / "class/kgsl/kgsl-3d0/gpubusy"), "clock_hz": _read(sys_ / "class/kgsl/kgsl-3d0/gpuclk")}
    irqs = {}
    lines = _read(proc / "interrupts").splitlines()
    ncpu = len(lines[0].split()) if lines else 0
    for line in lines[1:]:
        num, _, rest = line.partition(":")
        parts = rest.split()
        if num.strip().isdigit() and IRQ_NAMES.search(" ".join(parts[ncpu:])):
            irqs[num.strip()] = {"name": " ".join(parts[ncpu:]), "per_cpu": [int(x) for x in parts[:ncpu] if x.isdigit()],
                                 "affinity": _read(proc / "irq" / num.strip() / "smp_affinity_list")}
    nics = {}
    for n in sorted((sys_ / "class/net").glob("*")):
        uevent = _read(n / "device/uevent")
        if "DEVTYPE=usb_interface" not in uevent and "/usb" not in os.path.realpath(n).replace("\\", "/"):
            continue
        drv = re.search(r"^DRIVER=(\S+)", uevent, re.M)
        nics[n.name] = {"driver": drv.group(1) if drv else "", "speed_mbps": _read(n / "speed"), "mtu": _read(n / "mtu"),
                        **{k: int(_read(n / "statistics" / k, "0") or 0) for k in NIC_STATS}}
    return {"t": time.monotonic(), "procs": procs, "cores": cores, "thermal_c": thermal, "gpu": gpu, "irqs": irqs, "nics": nics}


def _gpu_busy(a: str, b: str) -> float | None:
    try:
        (ua, ta), (ub, tb) = (map(int, a.split()), map(int, b.split()))
    except ValueError:
        return None
    return round(100.0 * ub / tb, 1) if tb else (round(100.0 * ua / ta, 1) if ta else None)


def summarise(a: dict, b: dict, clk_tck: int) -> dict:
    """Deltas between two collect() results: CPU % (100 = one core), core busy %, interrupt and packet counts over the interval."""
    dt = max(b["t"] - a["t"], 1e-9)
    pct = lambda d: round(100.0 * d / clk_tck / dt, 1)  # noqa: E731
    procs = []
    for pid, p in b["procs"].items():
        pa = a["procs"].get(pid)
        if pa is None:
            continue
        threads = [{"tid": tid, "comm": t["comm"], "cpu_pct": pct(t["ticks"] - pa["task"][tid]["ticks"]), "policy": t["policy"],
                    "rt_priority": t["rt_priority"], "last_cpu": t["cpu"]} for tid, t in p["task"].items() if tid in pa["task"]]
        procs.append({"pid": int(pid), "cmdline": p["cmdline"][:120], "cpu_pct": pct(p["ticks"] - pa["ticks"]), "rss": p.get("VmRSS", ""),
                      "policy": p["policy"], "rt_priority": p["rt_priority"], "cpus_allowed": p.get("Cpus_allowed_list", ""),
                      "threads": sorted(threads, key=lambda t: -t["cpu_pct"])})
    cores = {}
    for name, c in b["cores"].items():
        ca = a["cores"].get(name, {})
        d_total = c.get("total", 0) - ca.get("total", 0)
        busy = round(100.0 * (c.get("busy", 0) - ca.get("busy", 0)) / d_total, 1) if d_total > 0 else None
        cores[name] = {**{k: v for k, v in c.items() if k not in ("busy", "total")}, "busy_pct": busy}
    irqs = {n: {"name": i["name"], "affinity": i["affinity"], "per_cpu_delta": [y - x for x, y in zip(a["irqs"].get(n, i)["per_cpu"], i["per_cpu"])]}
            for n, i in b["irqs"].items()}
    nics = {n: {**{k: v for k, v in c.items() if k not in NIC_STATS},
                **{f"{k}_delta": c[k] - a["nics"].get(n, c)[k] for k in NIC_STATS}} for n, c in b["nics"].items()}
    return {"interval_s": round(dt, 3), "total_cpu_pct": round(sum(p["cpu_pct"] for p in procs), 1),
            "procs": sorted(procs, key=lambda p: -p["cpu_pct"]), "cores": cores, "thermal_c": b["thermal_c"],
            "max_temp_c": max(b["thermal_c"].values(), default=None), "gpu_busy_pct": _gpu_busy(a["gpu"]["busy"], b["gpu"]["busy"]),
            "gpu_clock_hz": b["gpu"]["clock_hz"], "irqs": irqs, "nics": nics}


def nv12_copy_bytes(w: int, h: int) -> int:
    """modeld's frame_copy_size (stride * (y_height + uv_height), openpilot nv12_info.py), per camera frame."""
    up = lambda v, a: (v + a - 1) // a * a  # noqa: E731
    return up(w, 128) * (up(h, 32) + up(h // 2, 16))


def bench(w: int, h: int, reps: int = 50) -> dict:
    """Median ms on this CPU: CRC-32 of one INFER frame (the client's checksum) and the copy of two NV12 frames (modeld's np.copyto)."""
    import numpy as np
    frame = np.random.default_rng(0).integers(0, 255, INFER_FRAME_BYTES, dtype=np.uint8)
    src = np.ones((2, nv12_copy_bytes(w, h)), dtype=np.uint8)
    dst = np.empty_like(src)

    def med(fn) -> float:
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t) * 1e3)
        return round(statistics.median(ts), 3)
    return {"cpu": _cpu_now(), "frame": f"{w}x{h}", "crc32_infer_ms": med(lambda: zlib.crc32(memoryview(frame))),
            "copy_two_nv12_ms": med(lambda: np.copyto(dst, src)), "copy_bytes": int(src.nbytes)}


def _cpu_now() -> int | None:
    try:
        return parse_stat(Path("/proc/self/stat").read_text())["cpu"]
    except (OSError, IndexError, ValueError):
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--interval", type=float, default=10.0, help="seconds between the two samples (default 10)")
    ap.add_argument("--root", default="/", help="filesystem root holding proc/ and sys/ (tests)")
    ap.add_argument("--bench", action="store_true", help="also time CRC-32 of one INFER frame and the copy of two NV12 frames")
    ap.add_argument("--frame", default="1928x1208", help="camera size for --bench (modeld logs it at start; 1344x760 on OS04C10)")
    ap.add_argument("--out", help="write the JSON here instead of stdout")
    a = ap.parse_args(argv)
    root = Path(a.root)
    clk = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
    first = collect(root)
    time.sleep(max(a.interval, 0.0))
    out = summarise(first, collect(root), clk)
    if a.bench:
        w, h = (int(x) for x in a.frame.lower().split("x"))
        out["bench"] = bench(w, h)
    text = json.dumps(out, indent=1)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
