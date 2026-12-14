"""3D box geometry for the box3d format (see twvp/format.py and docs/FORMAT.md)."""
from __future__ import annotations

import math

import numpy as np


def rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """R = Rz(roll) @ Rx(pitch) @ Ry(yaw), angles in degrees, camera frame x right / y down / z forward."""
    c, a, b = np.radians([roll, pitch, yaw])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    return Rz @ Rx @ Ry


def euler(R) -> tuple[float, float, float]:
    """Inverse of rot(): (roll, pitch, yaw) in degrees, yaw canonicalised to [-90, 90)
    (a box is unchanged by a 180-degree turn about its vertical axis)."""
    R = np.asarray(R, dtype=float)
    pitch = math.asin(max(-1.0, min(1.0, R[2, 1])))
    roll = math.atan2(-R[0, 1], R[1, 1])
    yaw = math.atan2(-R[2, 0], R[2, 2])
    roll, pitch, yaw = (math.degrees(v) for v in (roll, pitch, yaw))
    while yaw >= 90:
        yaw -= 180
    while yaw < -90:
        yaw += 180
    return roll, pitch, yaw


def from_omni3d(ann: dict):
    """Omni3D annotation -> ([x,y,z,sx,sy,sz,roll,pitch,yaw], residual). Sizes are measured from the
    8 corners in the object frame (Omni3D's `dimensions` order is not consistent); residual is how far
    the corners are from a perfect box (metres)."""
    C = np.asarray(ann["bbox3D_cam"], dtype=float)
    c = np.asarray(ann["center_cam"], dtype=float)
    R = np.asarray(ann["R_cam"], dtype=float)
    loc = (R.T @ (C - c).T).T
    ext = loc.max(0) - loc.min(0)
    resid = float(np.abs(np.abs(loc) - ext / 2).max())
    roll, pitch, yaw = euler(R)
    return [*c.tolist(), *ext.tolist(), roll, pitch, yaw], resid


def quantize(b):
    return [round(v, 2) for v in b[:6]] + [int(round(v)) for v in b[6:9]]


def corners(b) -> np.ndarray:
    """8x3 corners in the camera frame."""
    x, y, z, sx, sy, sz, roll, pitch, yaw = b
    s = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], dtype=float) * [sx / 2, sy / 2, sz / 2]
    return (rot(roll, pitch, yaw) @ s.T).T + [x, y, z]


def project(K, pts) -> np.ndarray:
    pts = np.asarray(pts, dtype=float)
    uv = (np.asarray(K) @ pts.T).T
    return uv[:, :2] / uv[:, 2:3]


def dist(b) -> float:
    """Centre distance from the camera, metres."""
    return float(math.sqrt(b[0] ** 2 + b[1] ** 2 + b[2] ** 2))


def centre_dist(a, b) -> float:
    return float(math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3))))


def yaw_err(a: float, b: float) -> float:
    """Heading difference in degrees, modulo 180 (box symmetry)."""
    d = abs(a - b) % 180
    return min(d, 180 - d)
