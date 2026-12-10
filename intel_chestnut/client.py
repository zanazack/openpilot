"""comma-side client for the Intel compute node, with deadline handling and fallback governor."""
from __future__ import annotations

import json
import socket
from collections import deque

import numpy as np

from .protocol import (BOOT_CLOCK, CHECKSUM, FLAG_RESET, FLAG_TRIM, HEADER, MAGIC, MAX_PAYLOAD, ChecksumError, DeadlineExceeded, MsgType,
                       ProtocolError, boot_ns, check_crc, clock, pack_frame, send_frame, tensor_parts, unpack_tensors, wall_ns)


class NodeError(RuntimeError):
    pass


class ClockJump(RuntimeError):
    """A wall clock (this host's or the node's) was stepped while ``clock_offset`` sampled it: the estimate is rejected."""


# clock_offset: how far apart (beyond their round trips) samples may be before it is a step. Rate differences between the two clocks
# (NTP slews at most 500 ppm) move the brackets by microseconds over a 16-sample measurement.
CLOCK_JUMP_SLACK_NS = 2_000_000


class IntelNodeClient:
    """Blocking client. Partial frames are buffered, so a missed deadline never desynchronises the stream."""

    def __init__(self, host: str, port: int, connect_timeout: float = 2.0):
        self.addr = (host, port)
        self.connect_timeout = connect_timeout
        self.sock: socket.socket | None = None
        self.contract: dict = {}
        self.seq = 0
        self.misses = 0
        self.checksum_errors = 0
        self.rtt_ms: deque[float] = deque(maxlen=200)
        self._rx = bytearray()
        self._reset_next = True
        self.last_capture_ns = 0  # the capture timestamp of the last INFER sent (0: the caller passes none)
        self.last_capture_age_ns = 0  # its age when it was sent, CLOCK_BOOTTIME
        # observation-only fields the caller adds to every health report (clock offset, capture clock name); never read back
        self.stats_extra: dict = {}

    def connect(self) -> dict:
        self.close()
        s = socket.create_connection(self.addr, timeout=self.connect_timeout)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock = s
        mt, _, _, _, payload = self._read_frame(clock() + self.connect_timeout)
        if mt != MsgType.HELLO:
            self.close()
            raise ProtocolError(f"expected HELLO, got {mt.name}")
        contract = json.loads(payload)
        if not isinstance(contract, dict) or contract.get("checksum") != CHECKSUM:
            self.close()
            raise ProtocolError(f"node does not negotiate {CHECKSUM} frame checksums; refusing it")
        self.contract = contract
        self._reset_next = True
        return self.contract

    def close(self) -> None:
        self._rx = bytearray()  # a new buffer, not clear(): a traceback may still hold a view of the old one
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None

    def _fill(self, need: int, deadline: float) -> None:
        while len(self._rx) < need:
            remaining = deadline - clock()
            if remaining <= 0:
                raise DeadlineExceeded("deadline exceeded")
            self.sock.settimeout(remaining)
            try:
                chunk = self.sock.recv(max(65536, need - len(self._rx)))
            except (socket.timeout, BlockingIOError):
                raise DeadlineExceeded("deadline exceeded") from None
            except OSError:
                self.close()
                raise
            if not chunk:
                self.close()  # later frames then fail at once ("not connected") instead of on a dead socket
                raise ConnectionError("node closed connection")
            self._rx += chunk

    def _read_frame(self, deadline: float):
        """Next frame, CRC checked and stripped. Any corruption closes the link (the stream position can no longer be trusted)."""
        self._fill(HEADER.size, deadline)
        magic, mtype, flags, _, seq, ts_ns, length = HEADER.unpack_from(self._rx, 0)
        if magic != MAGIC or length > MAX_PAYLOAD:
            self.close()
            raise ProtocolError("stream corrupted")
        self._fill(HEADER.size + length, deadline)
        end = HEADER.size + length
        try:
            n = check_crc(bytes(self._rx[:HEADER.size]), memoryview(self._rx)[HEADER.size:end], mtype, seq)
            mt = MsgType(mtype)
        except ValueError:
            self.close()
            raise ProtocolError(f"unknown message type {mtype}") from None
        except ProtocolError as e:
            if isinstance(e, ChecksumError):
                self.checksum_errors += 1
            self.close()
            raise
        payload = bytes(self._rx[HEADER.size:HEADER.size + n])
        del self._rx[:end]
        return mt, flags, seq, ts_ns, payload

    def reset_state(self) -> None:
        """Ask the node to zero the model's recurrent state on the next request."""
        self._reset_next = True

    def send_stats(self, stats: dict) -> None:
        """Push a JSON health report to the node (shown in its status endpoint / event log). Best effort."""
        if self.sock is None:
            return
        try:
            self.sock.settimeout(0.05)
            self.sock.sendall(pack_frame(MsgType.STATS, 0, payload=json.dumps(stats).encode()))
        except socket.timeout:
            self.close()  # a send buffer that cannot take ~300 bytes in 50 ms: the peer stopped reading, and part of the frame may be out
        except OSError:
            pass

    def health(self, in_fallback: bool = False) -> dict:
        """Client-side health summary suitable for ``send_stats``."""
        r = np.array(self.rtt_ms) if self.rtt_ms else np.zeros(1)
        return {"rtt_p50_ms": float(np.percentile(r, 50)), "rtt_p99_ms": float(np.percentile(r, 99)),
                "rtt_max_ms": float(r.max()), "requests": self.seq, "deadline_misses": self.misses, "checksum_errors": self.checksum_errors,
                "in_fallback": bool(in_fallback), "capture_ns_last": self.last_capture_ns,
                "capture_age_at_send_ms": self.last_capture_age_ns / 1e6 if self.last_capture_ns else None, "capture_age_clock": BOOT_CLOCK,
                **self.stats_extra}

    def infer(self, tensors: dict[str, np.ndarray], deadline_s: float = 0.035, capture_ns: int = 0, trim: bool = False):
        """Send one frame, wait up to ``deadline_s``. Returns ``(outputs_dict, node_compute_s)``.

        ``capture_ns``: the frame's camera capture time on CLOCK_BOOTTIME (camerad's ``timestamp_eof``), sent as-is in the header; its age at
        send is taken on the same clock (``capture_age_at_send_ms`` in ``health``). 0: none.

        ``trim`` asks the node to leave out the recurrent hidden state (it keeps it itself) when it supports that; the
        ``outputs`` vector is zero-padded back to its full length so callers see the same shape either way.
        Raises DeadlineExceeded on a miss; the late response is discarded by sequence number.
        """
        if self.sock is None:
            raise ConnectionError("not connected")
        t_start = clock()
        t_end = t_start + deadline_s
        self.seq = (self.seq + 1) & 0xFFFFFFFF
        flags = FLAG_RESET if self._reset_next else 0
        trim_len = self.contract.get("trim_len") if trim else None
        if trim_len:
            flags |= FLAG_TRIM
        self._reset_next = False
        self.last_capture_ns = capture_ns
        if capture_ns:
            self.last_capture_age_ns = boot_ns() - capture_ns
        try:
            send_frame(self.sock, MsgType.INFER, self.seq, capture_ns, flags, tensor_parts(tensors), deadline=t_end)
        except socket.timeout:
            # part of the frame may be on the wire: anything sent after it would be read as its remainder
            self.misses += 1
            self.close()
            raise DeadlineExceeded("send timed out; link closed") from None
        except OSError:
            self.close()
            raise
        while True:
            try:
                mt, _, seq, ts_ns, payload = self._read_frame(t_end)
            except DeadlineExceeded:
                self.misses += 1
                raise
            if mt == MsgType.ERROR and seq not in (self.seq, 0):
                continue                    # the answer to an earlier frame that already missed its deadline
            if mt == MsgType.ERROR:
                if flags & FLAG_RESET:      # the node refused the frame before stepping the model: the reset has not happened yet
                    self._reset_next = True
                raise NodeError(payload.decode(errors="replace"))
            if mt == MsgType.RESULT and seq == self.seq:
                done = clock()
                if done > t_end:            # socket timeouts can overshoot (a timer tick on Windows): a result that completed late is a miss
                    self.misses += 1
                    raise DeadlineExceeded(f"result arrived {(done - t_end) * 1e3:.1f} ms after the deadline")
                self.rtt_ms.append((done - t_start) * 1e3)
                out = unpack_tensors(payload)
                if trim_len:
                    full = int(np.prod(self.contract["outputs"]["outputs"]["shape"]))
                    vec = out["outputs"]
                    if vec.size == trim_len:  # a node that ignored the flag sends the full vector: nothing to pad
                        padded = np.zeros(full, dtype=vec.dtype)
                        padded[:trim_len] = vec.reshape(-1)
                        out["outputs"] = padded   # flat, like the untrimmed reply (the node sends rt.step()'s flat vector)
                return out, ts_ns / 1e9
            # stale RESULT from an earlier missed deadline: skip

    def ping(self, timeout: float = 1.0) -> float:
        t = clock()
        self.sock.sendall(pack_frame(MsgType.PING, 0))
        while True:
            mt, *_ = self._read_frame(t + timeout)
            if mt == MsgType.PONG:
                return clock() - t

    def clock_offset(self, samples: int = 16, timeout: float = 1.0, wall_ns=wall_ns, total_s: float | None = None) -> dict:
        """PR-06: node wall clock (CLOCK_REALTIME) minus this host's (CLOCK_REALTIME), NTP-style, from ``samples`` PINGs (only with a
        node that advertises ``pong_clock`` in HELLO). Each sample brackets the node's reply time between this host's send and receive
        times; the sample with the smallest round trip is the estimate, and half its round trip bounds the error. Not for use between
        frames of a drive: a PING occupies the link for a round trip. ``timeout`` bounds each sample, ``total_s`` the whole measurement
        (DeadlineExceeded past it: offset unknown). Raises ClockJump when either wall clock was stepped while sampling."""
        if self.contract.get("pong_clock") != "unix_ns":
            raise ProtocolError("node does not report its clock in PONG")
        end = clock() + total_s if total_s is not None else float("inf")
        rows = []
        for _ in range(samples):
            t0 = wall_ns()
            p0 = clock()
            if p0 >= end:
                raise DeadlineExceeded(f"clock offset: {len(rows)} of {samples} PINGs within {total_s * 1e3:.0f} ms")
            if total_s is not None:
                self.sock.settimeout(max(end - p0, 1e-3))
            self.sock.sendall(pack_frame(MsgType.PING, 0, t0))
            while True:
                mt, _f, _s, node_ns, _p = self._read_frame(min(p0 + timeout, end))
                if mt == MsgType.PONG:
                    break
            rtt_ns = int((clock() - p0) * 1e9)
            rows.append((rtt_ns, node_ns - (t0 + rtt_ns // 2)))
        # Each sample puts the offset within +-rtt/2 of its own estimate. If the brackets have no common point, one of the wall clocks
        # was stepped during the measurement (NTP step, manual set, RTC resync): neither side of the step is the offset, so none is returned.
        lo = max(o - r / 2 for r, o in rows)
        hi = min(o + r / 2 for r, o in rows)
        if lo - hi > CLOCK_JUMP_SLACK_NS:
            raise ClockJump(f"wall clock stepped during the measurement: samples disagree by {(lo - hi) / 1e6:.1f} ms beyond their round trips")
        rows.sort()
        offs = np.array([o for _, o in rows], dtype=np.float64)
        best_rtt, best = rows[0]
        return {"offset_ms": best / 1e6, "error_bound_ms": best_rtt / 2e6, "min_rtt_ms": best_rtt / 1e6,
                "offset_spread_ms": float(offs.max() - offs.min()) / 1e6, "samples": samples}


class FallbackGovernor:
    """Decides when the node is healthy enough to drive, and when to fall back to the on-device model.

    * ``max_consecutive_misses`` late/failed frames in a row -> fallback.
    * more than ``max_miss_ratio`` x ``window`` misses among the last ``window`` frames -> fallback (counted from the first frame).
    * once in fallback, stay there for ``cooldown_s`` before retrying (and the node state is reset).

    Time is ``clock``: monotonic and high-resolution (perf_counter), so a wall-clock step can neither end a cooldown early nor extend it.
    """

    def __init__(self, max_consecutive_misses: int = 2, window: int = 100, max_miss_ratio: float = 0.05,
                 cooldown_s: float = 10.0, clock=clock):
        self.max_consecutive = max_consecutive_misses
        self.max_ratio = max_miss_ratio
        self.cooldown_s = cooldown_s
        self.clock = clock
        self._hist: deque[bool] = deque(maxlen=window)
        self._consecutive = 0
        self._fallback_until = 0.0

    @property
    def in_fallback(self) -> bool:
        return self.clock() < self._fallback_until

    def allow_node(self) -> bool:
        return not self.in_fallback

    def cooldown_remaining_s(self) -> float:
        return max(0.0, self._fallback_until - self.clock())

    def record(self, ok: bool) -> None:
        self._hist.append(ok)
        self._consecutive = 0 if ok else self._consecutive + 1
        too_many = self._consecutive >= self.max_consecutive
        # Against the full window, also before it has filled: misses already past the window's budget would trip it at
        # frame `window` anyway, so waiting would only leave ~5 s after every start or re-attach without a ratio rule.
        ratio = self._hist.count(False) / self._hist.maxlen
        if too_many or ratio > self.max_ratio:
            self.trip()

    def trip(self) -> None:
        """Enter the fallback cooldown immediately.

        Deadline misses still go through :meth:`record` and only trip after the consecutive or ratio limit.
        A confirmed silent failure (frozen image, stuck or jumped plan, hidden-state drift, absurd magnitude)
        is already persistent, so the comma four calls this once and stays on the small model for ``cooldown_s``
        instead of re-attaching on the next probe.
        """
        self._fallback_until = self.clock() + self.cooldown_s
        self._hist.clear()
        self._consecutive = 0

    @property
    def consecutive_misses(self) -> int:
        return self._consecutive

    def reset(self) -> None:
        """Forget history and any cooldown (used when the node has just been re-attached)."""
        self._hist.clear()
        self._consecutive = 0
        self._fallback_until = 0.0
