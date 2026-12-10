"""NumPy port of openpilot's NV12 perspective-warp frame preparation.

Mirrors ``tinygrad/examples/openpilot/compile_warp.py`` (``--layout yuv420``): nearest-neighbour
perspective warp of the Y plane and the de-interleaved U/V planes, then packing into the
model's 6-channel YUV420 tensor ``[6, H/2, W/2]`` (four Y sub-samples + U + V).

This lets the Intel node accept raw camera frames from the comma four, so the comma side
needs no GPU warp kernel and no tinygrad-compiled warp pickle.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class Nv12Geometry:
    width: int
    height: int
    stride: int
    y_height: int
    uv_height: int

    @property
    def size(self) -> int:
        return self.stride * (self.y_height + self.uv_height)

    def as_array(self) -> np.ndarray:
        return np.array([self.width, self.height, self.stride, self.y_height, self.uv_height], dtype=np.int32)

    @staticmethod
    def from_array(a) -> "Nv12Geometry":
        return Nv12Geometry(*(int(v) for v in np.asarray(a).reshape(-1)[:5]))


@lru_cache(maxsize=8)
def _grid(w_dst: int, h_dst: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.broadcast_to(np.arange(w_dst, dtype=np.float32).reshape(1, w_dst), (h_dst, w_dst)).reshape(-1)
    y = np.broadcast_to(np.arange(h_dst, dtype=np.float32).reshape(h_dst, 1), (h_dst, w_dst)).reshape(-1)
    return x, y


@lru_cache(maxsize=16)
def _indices(m_bytes: bytes, w_dst: int, h_dst: int, h_src: int, w_src: int, stride_pad: int) -> np.ndarray:
    """Source index for every destination pixel. Cached: the camera->model transform only changes
    when calibration updates, so steady-state warping is a pure gather."""
    m = np.frombuffer(m_bytes, dtype=np.float32).reshape(3, 3)
    x, y = _grid(w_dst, h_dst)
    src_x = m[0, 0] * x + m[0, 1] * y + m[0, 2]
    src_y = m[1, 0] * x + m[1, 1] * y + m[1, 2]
    src_w = m[2, 0] * x + m[2, 1] * y + m[2, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        src_x = src_x / src_w
        src_y = src_y / src_w
    # NaN/inf (degenerate transform) clamp to the border instead of raising
    xi = np.clip(np.nan_to_num(np.round(src_x), nan=0.0, posinf=w_src - 1, neginf=0.0), 0, w_src - 1).astype(np.int32)
    yi = np.clip(np.nan_to_num(np.round(src_y), nan=0.0, posinf=h_src - 1, neginf=0.0), 0, h_src - 1).astype(np.int32)
    idx = yi * (w_src + stride_pad) + xi
    idx.flags.writeable = False
    return idx


def warp_perspective(src_flat: np.ndarray, m_inv: np.ndarray, dst_shape: tuple[int, int],
                     src_shape: tuple[int, int], stride_pad: int) -> np.ndarray:
    """Nearest-neighbour warp. ``dst_shape=(w, h)``, ``src_shape=(h, w)``; returns flat uint8."""
    w_dst, h_dst = dst_shape
    h_src, w_src = src_shape
    m = np.ascontiguousarray(m_inv, dtype=np.float32)
    return src_flat[_indices(m.tobytes(), w_dst, h_dst, h_src, w_src, stride_pad)]


_UV_SCALE = np.array([[1.0, 1.0, 0.5], [1.0, 1.0, 0.5], [2.0, 2.0, 1.0]], dtype=np.float32)


def _pack_yuv420(yuv: np.ndarray) -> np.ndarray:
    h = (yuv.shape[0] * 2) // 3
    w = yuv.shape[1]
    return np.concatenate([
        yuv[0:h:2, 0::2], yuv[1:h:2, 0::2], yuv[0:h:2, 1::2], yuv[1:h:2, 1::2],
        yuv[h:h + h // 4].reshape(h // 2, w // 2),
        yuv[h + h // 4:h + h // 2].reshape(h // 2, w // 2),
    ], axis=0).reshape(6, h // 2, w // 2)


def prepare_frame(frame: np.ndarray, m_inv: np.ndarray, geom: Nv12Geometry,
                  model_w: int, model_h: int) -> np.ndarray:
    """One NV12 frame (flat uint8, ``geom.size`` bytes) -> ``[6, model_h/2, model_w/2]`` uint8."""
    cam_w, cam_h, stride = geom.width, geom.height, geom.stride
    m_inv = np.asarray(m_inv, dtype=np.float32)
    m_uv = m_inv * _UV_SCALE
    uv = frame[stride * geom.y_height: stride * geom.y_height + geom.uv_height * stride].reshape(geom.uv_height, stride)
    y = warp_perspective(frame[:cam_h * stride], m_inv, (model_w, model_h), (cam_h, cam_w), stride - cam_w)
    u = warp_perspective(uv[:cam_h // 2, :cam_w:2].reshape(-1), m_uv, (model_w // 2, model_h // 2),
                         (cam_h // 2, cam_w // 2), 0)
    v = warp_perspective(uv[:cam_h // 2, 1:cam_w:2].reshape(-1), m_uv, (model_w // 2, model_h // 2),
                         (cam_h // 2, cam_w // 2), 0)
    yuv = np.concatenate([y, u, v]).reshape(model_h * 3 // 2, model_w)
    return _pack_yuv420(yuv)


_VIEW_FROM_DEVICE = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
_MEDMODEL_CY = 47.6
_MODEL_INTRINSICS = {   # (focal length, cx, cy) of openpilot's medmodel (main camera) and sbigmodel (wide camera) frames, 512x256
    False: (910.0, 256.0, _MEDMODEL_CY),
    True: (455.0, 256.0, 0.5 * (256 + _MEDMODEL_CY)),
}


def _rot_from_euler(rpy) -> np.ndarray:
    r, p, y = (float(v) for v in rpy)
    cx, sx, cy, sy, cz, sz = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def calib_warp_matrix(device_from_calib_euler, focal_length: float, cam_w: int, cam_h: int, wide_model_frame: bool = False) -> np.ndarray:
    """openpilot's ``get_warp_matrix``: camera pixels from model-frame pixels, for ``prepare_frame``'s ``m_inv``.

    ``device_from_calib_euler`` is ``extrinsicsCalibration.rpyCalib``; the camera is a pinhole with principal point at the centre
    (openpilot's ``CameraConfig.intrinsics``). ``wide_model_frame`` selects the sbigmodel frame used for the wide camera input.
    """
    fl, cx, cy = _MODEL_INTRINSICS[bool(wide_model_frame)]
    model_from_calib = np.array([[fl, 0.0, cx], [0.0, fl, cy], [0.0, 0.0, 1.0]]) @ _VIEW_FROM_DEVICE
    cam = np.array([[focal_length, 0.0, cam_w / 2.0], [0.0, focal_length, cam_h / 2.0], [0.0, 0.0, 1.0]])
    return (cam @ _VIEW_FROM_DEVICE @ _rot_from_euler(device_from_calib_euler) @ np.linalg.inv(model_from_calib)).astype(np.float32)


def prepare_frames(frames: np.ndarray, tfms: np.ndarray, geom: Nv12Geometry,
                   model_w: int, model_h: int) -> np.ndarray:
    """``frames [N, size]``, ``tfms [N, 3, 3]`` -> ``[N, 6, model_h/2, model_w/2]`` uint8."""
    return np.stack([prepare_frame(frames[i], tfms[i], geom, model_w, model_h) for i in range(frames.shape[0])])
