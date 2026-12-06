"""The hazard detector's own frame channel (D-24): a downscaled road-camera picture from the comma four to the node, beside the 20 Hz model link.

Why a second channel: in the default "warped" input mode the comma four sends only the 128 x 256 YUV model input, far too small for detecting
a person at 50 m. So the comma four also sends, right after each RESULT (when the link is idle until the next camera frame) and at most
``hz`` times a second (20, every model frame, since D-33), the road-camera NV12 frame subsampled by an integer step to ~640 px wide: 640 x 402 + chroma = 386 KB for the
OX03C10 (1928 x 1208, step 3), 640 x 380 = 365 KB for the OS04C10 (1344 x 760, step 2). It goes over its own TCP connection to its own
node port, so a slow or broken detector channel can never stall, corrupt or reorder the model stream, and the node's detector process
(``hazard_node``) owns that socket, not the node process.

Frame: the standard 24-byte header + CRC-32 trailer (``protocol``), message type ``DETFRAME``, ``ts_ns`` = the comma four's capture time
(monotonic ns, informational), payload a tensor bundle:

  y         uint8 [h, w]            luma, subsampled
  uv        uint8 [h/2, w/2, 2]     interleaved chroma, subsampled
  geom      float32 [15]            cam_w, cam_h, step, x0, y0, focal (0 = unknown), road-camera warp tfm (9, row-major; zeros = none)
  frame_id  int64 [1]               the road camera's VisionIPC frame id

The node advertises the channel in HELLO as ``"hazard": {"version": 1, "port": ..., "hz": ..., "width": 640}``; a client that does not see
it sends nothing, and an older node never advertises it.
"""
from __future__ import annotations

import socket
import threading
import time
from dataclasses import dataclass

import numpy as np

from .protocol import MsgType, ProtocolError, send_frame, tensor_parts, unpack_tensors
from .warp import Nv12Geometry

DET_PORT = 5602
DET_WIDTH = 640
DET_HZ = 20.0         # D-33 (2026-12-04): every model frame; ~386 KB x 20 = 61.8 Mbit/s on the comma link
SEND_TIMEOUT_S = 0.2       # a det frame that cannot leave in this time: drop the channel (the model link is not touched)
RETRY_S = 2.0
MAX_DIM = 4096


def choose_step(cam_w: int, width: int = DET_WIDTH) -> int:
    return max(1, int(round(cam_w / width)))


def det_shape(cam_w: int, cam_h: int, width: int = DET_WIDTH) -> tuple[int, int, int, int, int]:
    """(step, out_w, out_h, x0, y0): the subsampled picture is ``out_w x out_h`` taken every ``step`` pixels from (x0, y0), centred."""
    s = choose_step(cam_w, width)
    out_w = min(width, cam_w // s) // 2 * 2
    out_h = (cam_h // s) // 2 * 2
    x0 = (cam_w - out_w * s) // 2 // 2 * 2
    y0 = (cam_h - out_h * s) // 2 // 2 * 2
    return s, out_w, out_h, x0, y0


def subsample_nv12(buf: np.ndarray, geom: Nv12Geometry, width: int = DET_WIDTH) -> tuple[np.ndarray, np.ndarray, tuple]:
    """One NV12 camera buffer (flat uint8, ``geom.size`` bytes) -> (y [h, w], uv [h/2, w/2, 2], (step, x0, y0)). Copies only the samples kept."""
    s, w, h, x0, y0 = det_shape(geom.width, geom.height, width)
    b = np.asarray(buf, dtype=np.uint8).reshape(-1)
    yp = b[:geom.stride * geom.y_height].reshape(geom.y_height, geom.stride)
    uvp = b[geom.stride * geom.y_height:geom.stride * (geom.y_height + geom.uv_height)].reshape(geom.uv_height, geom.stride // 2, 2)
    y = np.ascontiguousarray(yp[y0:y0 + h * s:s, x0:x0 + w * s:s])
    uv = np.ascontiguousarray(uvp[y0 // 2:y0 // 2 + (h // 2) * s:s, x0 // 2:x0 // 2 + (w // 2) * s:s])
    return y, uv, (s, x0, y0)


def pack_detframe(y: np.ndarray, uv: np.ndarray, cam_w: int, cam_h: int, step: int, x0: int, y0: int, focal: float = 0.0,
                  tfm: np.ndarray | None = None, frame_id: int = 0) -> list:
    g = np.zeros(15, np.float32)
    g[:6] = (cam_w, cam_h, step, x0, y0, focal)
    if tfm is not None:
        g[6:] = np.asarray(tfm, dtype=np.float32).reshape(9)
    return tensor_parts({"y": y, "uv": uv, "geom": g, "frame_id": np.array([frame_id], np.int64)})


@dataclass
class DetFrame:
    y: np.ndarray
    uv: np.ndarray
    cam_w: int
    cam_h: int
    step: int
    x0: int
    y0: int
    focal: float
    tfm: np.ndarray | None
    frame_id: int
    t_rx: float


def unpack_detframe(payload, t_rx: float = 0.0) -> DetFrame:
    """Validate and unpack a DETFRAME payload (ProtocolError for anything malformed: the frame is dropped, never run)."""
    t = unpack_tensors(payload)
    try:
        y, uv, g, fid = t["y"], t["uv"], t["geom"], t["frame_id"]
    except KeyError as e:
        raise ProtocolError(f"det frame without {e}") from None
    if y.dtype != np.uint8 or y.ndim != 2 or uv.dtype != np.uint8 or uv.shape != (y.shape[0] // 2, y.shape[1] // 2, 2):
        raise ProtocolError(f"det frame planes {y.shape} {y.dtype} / {uv.shape} {uv.dtype} are not NV12")
    if not (32 <= y.shape[0] <= MAX_DIM and 32 <= y.shape[1] <= MAX_DIM) or y.shape[0] % 2 or y.shape[1] % 2:
        raise ProtocolError(f"det frame size {y.shape} out of range")
    if g.dtype != np.float32 or g.size != 15 or not np.isfinite(g).all() or fid.dtype != np.int64 or fid.size != 1:
        raise ProtocolError("det frame geom / frame_id malformed")
    cam_w, cam_h, step, x0, y0 = (int(v) for v in g[:5])
    if not (0 < cam_w <= 2 * MAX_DIM and 0 < cam_h <= 2 * MAX_DIM and 1 <= step <= 16 and 0 <= x0 < cam_w and 0 <= y0 < cam_h):
        raise ProtocolError(f"det frame geometry {g[:5].tolist()} out of range")
    tfm = g[6:].reshape(3, 3).astype(np.float64) if np.any(g[6:]) else None
    return DetFrame(y, uv, cam_w, cam_h, step, x0, y0, float(g[5]), tfm, int(fid[0]), t_rx)


class DetFrameSender:
    """comma four side: one background thread, one socket. ``offer`` is called from modeld's loop after a RESULT and never blocks it: it only
    records which buffer to read; the thread subsamples (a seqlock generation check discards a copy that raced the next frame) and sends.
    Any failure closes the channel and retries after RETRY_S; the model link is never touched."""

    def __init__(self, host: str, port: int, hz: float = DET_HZ, width: int = DET_WIDTH, connect_timeout: float = 0.5, clock=time.monotonic):
        self.addr = (host, port)
        self.period = 1.0 / max(float(hz), 0.1)
        self.width = width
        self.connect_timeout = connect_timeout
        self.clock = clock
        self.sock: socket.socket | None = None
        self.gen = 0                      # bumped by the owner before it overwrites the buffer
        self._job = None
        self._cv = threading.Condition()
        self._stop = False
        self._last = float("-inf")
        self._retry_at = 0.0
        self.sent = self.dropped = self.raced = self.errors = 0
        self.bytes = 0
        self.copy_ms: list[float] = []
        self.thread = threading.Thread(target=self._run, name="det-frame-tx", daemon=True)
        self.thread.start()

    def due(self, now: float | None = None) -> bool:
        now = self.clock() if now is None else now
        return now - self._last >= self.period * 0.9 and now >= self._retry_at

    def offer(self, buf: np.ndarray, geom: Nv12Geometry, tfm=None, frame_id: int = 0, capture_ns: int = 0, focal: float = 0.0) -> bool:
        now = self.clock()
        if not self.due(now):
            return False
        self._last = now
        with self._cv:
            if self._job is not None:
                self.dropped += 1
            self._job = (buf, geom, None if tfm is None else np.array(tfm, np.float32), int(frame_id), int(capture_ns), float(focal), self.gen)
            self._cv.notify()
        return True

    def close(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify()
        self._drop()

    def _drop(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None

    def _run(self) -> None:
        _lower_priority()
        while True:
            with self._cv:
                while self._job is None and not self._stop:
                    self._cv.wait(0.5)
                if self._stop:
                    return
                job, self._job = self._job, None
            buf, geom, tfm, fid, cap, focal, gen = job
            try:
                t0 = time.perf_counter()
                y, uv, (s, x0, y0) = subsample_nv12(buf, geom, self.width)
                self.copy_ms.append((time.perf_counter() - t0) * 1e3)
                del self.copy_ms[:-200]
                if gen != self.gen:       # the owner started writing the next frame while we copied: discard
                    self.raced += 1
                    continue
                if self.sock is None:
                    s_ = socket.create_connection(self.addr, timeout=self.connect_timeout)
                    s_.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self.sock = s_
                parts = pack_detframe(y, uv, geom.width, geom.height, s, x0, y0, focal, tfm, fid)
                send_frame(self.sock, MsgType.DETFRAME, fid & 0xFFFFFFFF, cap, 0, parts, deadline=time.perf_counter() + SEND_TIMEOUT_S)
                self.sent += 1
                self.bytes += sum(len(p) for p in parts)
            except (OSError, ValueError, ProtocolError):
                self.errors += 1
                self._drop()
                self._retry_at = self.clock() + RETRY_S

    def summary(self) -> dict:
        c = np.array(self.copy_ms) if self.copy_ms else np.zeros(1)
        return {"sent": self.sent, "dropped": self.dropped, "raced": self.raced, "errors": self.errors, "bytes": self.bytes,
                "copy_ms_p50": float(np.percentile(c, 50)), "copy_ms_p99": float(np.percentile(c, 99)), "connected": self.sock is not None}


def _lower_priority() -> None:
    """Linux: this thread to SCHED_OTHER at nice 10 (absolute), so it never competes with a real-time caller (openpilot's modeld and the
    node both run real-time policies). Elsewhere a no-op."""
    import os
    try:
        os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
    except (AttributeError, OSError):
        pass
    try:
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
    except (AttributeError, OSError):
        pass
