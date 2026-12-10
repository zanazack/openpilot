"""Wire protocol between the comma four (client) and the Intel compute node (server).

Frame = 24-byte header + payload. All integers little-endian.

  magic   4s   b"ICN1"
  type    u8   MsgType
  flags   u8   bit0: server reset recurrent state before this request (request) /
                      state was reset (response)
               bit1 (request): reply with only the first ``trim_len`` outputs (the node advertises ``trim_len`` in HELLO);
                      the recurrent hidden state stays on the node and is not sent
               bit2: the frame ends in a CRC-32 trailer (every TCP frame, both directions; see below)
  rsvd    u16
  seq     u32  request sequence number, echoed in the response
  ts_ns   u64  request: capture timestamp (client clock, opaque to server)
                response: node compute time in ns
                PING: optional client wall clock (Unix ns) at send; PONG: the node's wall clock (Unix ns) at reply when HELLO
                says ``"pong_clock": "unix_ns"`` (older nodes sent 0; nothing else reads it)
  length  u32  payload bytes, including the 4-byte trailer

Trailer: u32 CRC-32 (zlib) over the header and the payload. TCP's 16-bit checksum (often computed by the NIC) is all that
otherwise guards a USB-Ethernet link; with the trailer every single- and double-bit error and every burst up to 32 bits in a frame
is caught, anything else with probability 1 - 2**-32. The node advertises ``"checksum": "crc32"`` in HELLO and both ends refuse
a peer that does not checksum: there is no unchecked mode. UDP sensor datagrams (fire-and-forget, observe-only) carry no trailer.

Tensor bundle payload: u8 count, then per tensor
  u8 name_len, name, u8 dtype_code, u8 ndim, ndim x u32 dims, raw little-endian data.

Frame identity: a node whose HELLO says ``"frame_id": "infer_tensor"`` accepts an optional ``frame_id`` tensor in INFER (1 or 2
integers: the comma four's VisionIPC frame id of the road and wide camera frame). It tells a frozen camera (same bytes, new frame id)
from a frame sent twice (same bytes, same frame id; refused with ERROR, never run). Older nodes ignore the tensor (it is not a model
input) and an older client simply does not send it, so both sides only add it when the other advertises / sends it.
"""
from __future__ import annotations

import enum
import json
import math
import socket
import struct
import sys
import time
import zlib

import numpy as np

MAGIC = b"ICN1"
HEADER = struct.Struct("<4sBBHIQI")
CRC = struct.Struct("<I")
CHECKSUM = "crc32"
MAX_PAYLOAD = 64 * 1024 * 1024
MAX_NDIM = 32
FLAG_RESET = 0x01
FLAG_TRIM = 0x02
FLAG_CRC = 0x04
FRAME_ID = "frame_id"        # the INFER tensor and the HELLO key that advertises it
FRAME_ID_MODE = "infer_tensor"
DEFER_CRC_BYTES = 64 * 1024  # larger payloads: CRC computed while the kernel sends (send) / as the chunks arrive (receive)

# Absolute deadlines and round-trip times use this clock. time.monotonic is GetTickCount64 on Windows (15.6 ms steps): time between ticks went
# uncounted, so a 42 ms deadline was enforced anywhere from ~26 to ~58 ms there. On Linux both are CLOCK_MONOTONIC.
clock = time.perf_counter

# Wall clock (Unix ns) for clock-offset measurement (PING / PONG). On Linux this is CLOCK_REALTIME, what NTP / PTP discipline. On Windows
# Python 3.12's time.time_ns() advances in 1-16 ms steps, so there it is anchored once and advanced by perf_counter (offsets measured
# between two Windows processes then carry the anchors' up-to-one-step error).
if sys.platform == "win32":
    _WALL_ANCHOR = (time.time_ns(), time.perf_counter_ns())

    def wall_ns() -> int:
        return _WALL_ANCHOR[0] + time.perf_counter_ns() - _WALL_ANCHOR[1]
else:
    wall_ns = time.time_ns

# CLOCK_BOOTTIME (ns): openpilot's nanos_since_boot, the clock of camerad's timestamp_eof and of C++ logMonoTime. Frame ages on the comma
# four are computed on it. Hosts without it (Windows) fall back to perf_counter (monotonic, high resolution; see ``clock``).
_BOOTTIME = getattr(time, "CLOCK_BOOTTIME", None)
BOOT_CLOCK = "CLOCK_BOOTTIME" if _BOOTTIME is not None else "perf_counter (no CLOCK_BOOTTIME on this host)"


def boot_ns() -> int:
    return time.clock_gettime_ns(_BOOTTIME) if _BOOTTIME is not None else time.perf_counter_ns()

_DTYPES = {1: np.dtype("<u1"), 2: np.dtype("<f4"), 3: np.dtype("<i4"), 4: np.dtype("<f2"), 5: np.dtype("<i8")}
_CODES = {v: k for k, v in _DTYPES.items()}


class MsgType(enum.IntEnum):
    HELLO = 1  # server -> client: JSON contract
    INFER = 2  # client -> server: tensor bundle
    RESULT = 3  # server -> client: tensor bundle
    RESET = 4  # client -> server: zero recurrent state
    PING = 5
    PONG = 6
    ERROR = 7  # server -> client: utf-8 message
    STATS = 8  # client -> server: JSON health report (round trips, misses, fallback state)
    DETFRAME = 9  # client -> node detector channel only (hazard_link.py): subsampled road-camera frame; never on the model link


class ProtocolError(Exception):
    pass


class UncheckedFrame(ProtocolError):
    """A frame without the CRC trailer: the peer does not checksum, so it is refused."""


class ChecksumError(ProtocolError):
    """A complete frame whose CRC trailer does not match: corrupted on the link. ``mtype``/``seq`` are as read (untrusted)."""

    def __init__(self, msg: str, mtype: int = 0, seq: int = 0):
        super().__init__(msg)
        self.mtype = mtype
        self.seq = seq


class DeadlineExceeded(TimeoutError):
    pass


def tensor_parts(tensors: dict[str, np.ndarray]) -> list:
    """The tensor bundle as a list of buffers (array data is referenced, not copied): for ``send_frame`` / ``b"".join``."""
    parts: list = [struct.pack("<B", len(tensors))]
    for name, arr in tensors.items():
        arr = np.ascontiguousarray(arr)
        dt = arr.dtype.newbyteorder("<")
        if dt not in _CODES:
            raise ProtocolError(f"unsupported dtype {arr.dtype} for {name!r}")
        nb = name.encode()
        parts.append(struct.pack("<B", len(nb)) + nb + struct.pack("<BB", _CODES[dt], arr.ndim) + struct.pack(f"<{arr.ndim}I", *arr.shape))
        parts.append(memoryview(arr.astype(dt, copy=False)).cast("B") if arr.size else b"")
    return parts


def pack_tensors(tensors: dict[str, np.ndarray]) -> bytes:
    return b"".join(tensor_parts(tensors))


def send_frame(sock: socket.socket, mtype: MsgType, seq: int = 0, ts_ns: int = 0, flags: int = 0, parts: list | tuple = (),
               deadline: float | None = None) -> None:
    """Send one frame without first joining the payload into a single buffer (a 393 KB frame is otherwise copied three times).

    Uses scatter-gather ``sendmsg`` where the platform has it (Linux: the comma four and the node); elsewhere joins and ``sendall``s.
    A payload of DEFER_CRC_BYTES or more is handed to the kernel before its CRC is computed: the CRC (88 us for a 393 KB frame on the
    reference laptop) then runs while the kernel is still putting the payload on the wire, and only the 4-byte trailer follows.
    ``deadline`` (absolute, ``clock()``) bounds the whole frame (``socket.timeout`` past it); without it each send call gets the socket's own
    timeout afresh, so a peer that drains a little at a time could hold the sender for many timeouts. A frame that timed out may be partly
    on the wire: the stream is then unusable.
    """
    n = sum(len(p) for p in parts) + CRC.size
    hdr = HEADER.pack(MAGIC, int(mtype), flags | FLAG_CRC, 0, seq, ts_ns, n)
    bufs = [memoryview(hdr), *(memoryview(p).cast("B") for p in parts if len(p))]
    defer = n - CRC.size >= DEFER_CRC_BYTES
    if defer:
        _send_bufs(sock, list(bufs), deadline)
    crc = zlib.crc32(hdr)
    for b in bufs[1:]:
        crc = zlib.crc32(b, crc)
    if defer:
        _send_bufs(sock, [memoryview(CRC.pack(crc))], deadline)
    else:
        _send_bufs(sock, [*bufs, memoryview(CRC.pack(crc))], deadline)


def _time_left(sock: socket.socket, deadline: float | None) -> None:
    if deadline is not None:
        remaining = deadline - clock()
        if remaining <= 0:
            raise socket.timeout("send deadline exceeded")
        sock.settimeout(remaining)


def _send_bufs(sock: socket.socket, bufs: list, deadline: float | None = None) -> None:
    if not hasattr(sock, "sendmsg"):
        _time_left(sock, deadline)
        sock.sendall(b"".join(bufs))  # sendall's timeout is the total for the call
        return
    while bufs:
        _time_left(sock, deadline)
        sent = sock.sendmsg(bufs)
        while sent and bufs:
            if sent >= len(bufs[0]):
                sent -= len(bufs[0])
                bufs.pop(0)
            else:
                bufs[0] = bufs[0][sent:]
                sent = 0


def unpack_tensors(buf: bytes | memoryview, copy: bool = True) -> dict[str, np.ndarray]:
    """``copy=False`` returns read-only views into ``buf`` (zero-copy; ``buf`` must stay alive).

    Anything but an exact bundle (unknown dtype, more than MAX_NDIM dims, data past the end, a repeated name, trailing bytes)
    raises ProtocolError; sizes are computed in Python integers, so no dims product can wrap around."""
    mv = memoryview(buf)
    off = 0
    try:
        (count,) = struct.unpack_from("<B", mv, off)
        off += 1
        out = {}
        for _ in range(count):
            (nl,) = struct.unpack_from("<B", mv, off)
            off += 1
            if off + nl > len(mv):
                raise ProtocolError("truncated tensor name")
            name = bytes(mv[off:off + nl]).decode()
            off += nl
            if name in out:
                raise ProtocolError(f"duplicate tensor {name!r}")
            code, ndim = struct.unpack_from("<BB", mv, off)
            off += 2
            if ndim > MAX_NDIM:
                raise ProtocolError(f"{name!r}: {ndim} dims (max {MAX_NDIM})")
            dims = struct.unpack_from(f"<{ndim}I", mv, off)
            off += 4 * ndim
            dt = _DTYPES[code]
            n = math.prod(dims) * dt.itemsize
            if off + n > len(mv):
                raise ProtocolError("truncated tensor data")
            arr = np.frombuffer(mv[off:off + n], dtype=dt).reshape(dims)
            out[name] = arr.copy() if copy else arr
            off += n
        if off != len(mv):
            raise ProtocolError(f"{len(mv) - off} trailing bytes after the tensor bundle")
        return out
    except (struct.error, KeyError, UnicodeDecodeError, ValueError) as e:
        raise ProtocolError(f"malformed tensor bundle: {e}") from e


def pack_frame(mtype: MsgType, seq: int = 0, ts_ns: int = 0, flags: int = 0, payload: bytes = b"") -> bytes:
    hdr = HEADER.pack(MAGIC, int(mtype), flags | FLAG_CRC, 0, seq, ts_ns, len(payload) + CRC.size)
    return b"".join((hdr, payload, CRC.pack(zlib.crc32(payload, zlib.crc32(hdr)))))


def check_crc(header, body, mtype: int = 0, seq: int = 0, crc: int | None = None) -> int:
    """Verify a received frame (``header`` = its 24 header bytes, ``body`` = the ``length`` bytes after it); returns the payload length.

    ``crc``: the CRC-32 of header + payload when the receiver already computed it while the bytes arrived.
    A frame without FLAG_CRC is a peer that does not checksum: UncheckedFrame (refused). A trailer that does not match: ChecksumError."""
    (flags,) = struct.unpack_from("<B", header, 5)
    if not flags & FLAG_CRC or len(body) < CRC.size:
        raise UncheckedFrame("peer does not checksum its frames; refusing (both ends must send the CRC-32 trailer)")
    n = len(body) - CRC.size
    with memoryview(body) as mv:
        got = CRC.unpack_from(mv, n)[0]
        want = zlib.crc32(mv[:n], zlib.crc32(header)) if crc is None else crc
    if got != want:
        raise ChecksumError(f"frame checksum mismatch (seq {seq}): corrupted on the link", mtype, seq)
    return n


def hello_payload(info: dict) -> bytes:
    return json.dumps(info).encode()


def recv_exact(sock: socket.socket, n: int, deadline: float | None = None) -> bytes:
    """Read exactly n bytes; ``deadline`` is an absolute ``clock()`` value."""
    return _recv(sock, n, deadline)[0]


def _recv(sock: socket.socket, n: int, deadline: float | None, crc_len: int = 0, crc: int = 0) -> tuple[bytearray, int]:
    """``recv_exact``, plus the CRC-32 (seeded with ``crc``) of the first ``crc_len`` bytes, updated chunk by chunk as they arrive."""
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        if deadline is not None:
            remaining = deadline - clock()
            if remaining <= 0:
                raise DeadlineExceeded("deadline exceeded")
            sock.settimeout(remaining)
        else:
            sock.settimeout(None)
        try:
            k = sock.recv_into(view[got:], n - got)
        except (socket.timeout, BlockingIOError):
            raise DeadlineExceeded("deadline exceeded") from None
        if k == 0:
            raise ConnectionError("peer closed connection")
        if got < crc_len:
            crc = zlib.crc32(view[got:min(got + k, crc_len)], crc)
        got += k
    if deadline is not None and clock() > deadline:     # the socket timeout overshot (a timer tick on Windows): late is late
        raise DeadlineExceeded("deadline exceeded")
    return buf, crc  # a bytearray: returning bytes(buf) would copy a 393 KB frame once more


def read_frame(sock: socket.socket, deadline: float | None = None, body_timeout: float | None = None):
    """Returns ``(MsgType, flags, seq, ts_ns, payload)``.

    ``deadline`` (absolute, ``clock()``) bounds the whole frame; ``body_timeout`` (seconds, counted from the end of the header) additionally bounds
    the payload, so a peer that sends a header and stalls cannot hold the reader for longer than that.
    The CRC trailer is checked (``check_crc``) and stripped: the payload returned is what the sender passed in."""
    hdr = recv_exact(sock, HEADER.size, deadline)
    magic, mtype, flags, _, seq, ts_ns, length = HEADER.unpack(hdr)
    if magic != MAGIC:
        raise ProtocolError(f"bad magic {magic!r}")
    if length > MAX_PAYLOAD:
        raise ProtocolError(f"payload too large: {length}")
    try:
        mt = MsgType(mtype)
    except ValueError:
        raise ProtocolError(f"unknown message type {mtype}") from None
    if body_timeout is not None:
        body_end = clock() + body_timeout
        deadline = body_end if deadline is None else min(deadline, body_end)
    payload, crc = _recv(sock, length, deadline, length - CRC.size, zlib.crc32(hdr)) if length else (bytearray(), None)
    del payload[check_crc(hdr, payload, mtype, seq, crc if length >= CRC.size else None):]
    return mt, flags, seq, ts_ns, payload
