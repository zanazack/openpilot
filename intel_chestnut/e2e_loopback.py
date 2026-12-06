"""Loopback end-to-end check: raw NV12 frames -> node (warp + OpenVINO model) -> outputs, on this machine.

    python scripts/e2e_loopback.py models/ov/big_ov.xml --device GPU --frames 200

With ``--connect host:port`` it is only a client of a node that is already running (the model argument is then ignored, write ``x``).
That mode needs NumPy and the comma-side modules only, so it runs on the comma four for gate G2 and the adapter qualification (D-18):
scripts/install_overlay.sh ships it as ``intel_chestnut/e2e_loopback.py`` in the openpilot branch, run there as

    cd /data/openpilot && python -m intel_chestnut.e2e_loopback x --connect 192.168.77.2:5599 --frames 20000 --trim

Reports client-observed latency (what modeld would see) with p99.9, the frames over the profile deadline (``--profile``, A = 42 ms)
and node-side compute time. Frames are synthetic; use real routes for accuracy validation (docs/VALIDATION.md).
"""
import argparse
import threading
import time

import numpy as np

from intel_chestnut.client import IntelNodeClient
from intel_chestnut.profiles import g2_link_ok, get_profile
from intel_chestnut.warp import Nv12Geometry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--hz", type=float, default=20.0, help="frame rate (0 = back-to-back)")
    ap.add_argument("--cam", default="1928x1208", help="camera WxH")
    ap.add_argument("--mode", choices=["warped", "nv12"], default="warped")
    ap.add_argument("--connect", help="host:port of an already-running node (separate process, no GIL sharing)")
    ap.add_argument("--trim", action="store_true", help="ask the node to leave out the recurrent hidden state (8 KB reply instead of 74 KB)")
    ap.add_argument("--profile", default="A", help="frames over this profile's deadline are counted as deadline misses (A 42 ms, B 40 ms)")
    args = ap.parse_args()
    deadline_ms = get_profile(args.profile).deadline_ms

    cam_w, cam_h = map(int, args.cam.split("x"))
    stride = (cam_w + 127) // 128 * 128
    geom = Nv12Geometry(cam_w, cam_h, stride, cam_h, cam_h // 2)

    if args.connect:
        host, _, port = args.connect.rpartition(":")
        srv = None
    else:
        from intel_chestnut.runtime import ModelRuntime
        from intel_chestnut.server import NodeServer
        rt = ModelRuntime(args.model, args.device)
        srv = NodeServer(rt, "127.0.0.1", 0)
        ready = threading.Event()
        threading.Thread(target=srv.serve_forever, args=(ready,), daemon=True).start()
        ready.wait()
        host, port = "127.0.0.1", srv.port

    c = IntelNodeClient(host, int(port))
    contract = c.connect()
    print("node device:", contract["device"], "| model", contract["model_w"], "x", contract["model_h"])
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 256, (2, geom.size), dtype=np.uint8)
    # near-identity centre-crop style transform so the warp does real resampling work
    tfm = np.stack([np.array([[1.8, 0, 0], [0, 1.8, 20], [0, 0, 1]], np.float32)] * 2)
    base = {"frames": frames, "tfm": tfm, "frame_geom": geom.as_array(),
            "desire": np.zeros(8, np.float32), "traffic_convention": np.array([[1, 0]], np.float32),
            "action_t": np.array([[0.2, 0.3]], np.float32)}
    if args.mode == "warped":
        from intel_chestnut.warp import prepare_frames
        base["new_img"] = prepare_frames(frames, tfm, geom, contract["model_w"], contract["model_h"])
        for k in ("frames", "tfm", "frame_geom"):
            del base[k]
    print("input mode:", args.mode, "| request bytes:", sum(v.nbytes for v in base.values()))
    key = "new_img" if "new_img" in base else "frames"
    first = []
    for i in range(10):  # what the comma four meets right after connecting
        base[key].reshape(-1)[0] = i
        t = time.perf_counter()
        c.infer(base, 30.0)
        first.append((time.perf_counter() - t) * 1e3)
    print("first 10 frames after connect (ms):", " ".join(f"{x:.0f}" for x in first))
    wall, node = [], []
    t0 = time.perf_counter()
    for i in range(args.frames):
        base[key].reshape(-1)[0] = i % 251  # a changing picture, like a camera (identical frames are flagged as a frozen camera)
        t = time.perf_counter()
        out, dt = c.infer(base, 1.0, trim=args.trim)
        wall.append((time.perf_counter() - t) * 1e3)
        if args.hz:  # run at the camera rate: idle gaps are what the real system has
            time.sleep(max(0.0, t0 + (i + 1) / args.hz - time.perf_counter()))
        node.append(dt * 1e3)
        assert np.isfinite(out["outputs"]).all()
    for name, a in (("client round trip", wall), ("node compute", node)):
        a = np.array(a)
        print(f"{name}: mean {a.mean():.1f} ms  p50 {np.percentile(a, 50):.1f}  p99 {np.percentile(a, 99):.1f}  "
              f"p99.9 {np.percentile(a, 99.9):.1f}  max {a.max():.1f}")
    late = int((np.array(wall) > deadline_ms).sum())
    print(f"deadline misses at {deadline_ms:g} ms (profile {args.profile.upper()}): {late} of {len(wall)}")
    ok = g2_link_ok(float(np.percentile(wall, 99)), late, args.profile)
    print(f"gate G2 (p99 < {deadline_ms:g} ms, 0 deadline misses; D-32):", "OK" if ok else "NOT met")
    if srv:
        srv.stop()
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
