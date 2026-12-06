"""Assignment 3 student starter geometry, using the course camera conventions.

Point arrays store one point per row. Mathematical equations use column
vectors. Marked STUDENT regions are the only regions removed in the starter.
"""
from __future__ import annotations

import numpy as np
from helpers import (EPS, camera_intrinsics, finite_matrix, points_array,
                     positive_depth_in_both, rotation_matrix)


def project_points(points_world, K, R, C):
    """Project world points with X_camera = R (X_world - C).

    Parameters
    ----------
    points_world : (N, 3) array
        World coordinates in meters. Each NumPy row is one point.
    K : (3, 3) array
        Pinhole intrinsics in pixels, with last row [0, 0, 1].
    R : (3, 3) array
        Rotation mapping world directions into camera directions.
    C : (3,) array
        Camera center in world coordinates, in meters.

    Returns
    -------
    pixels : (N, 2) float64
        Floating-point (u, v) image coordinates; NaN for invalid projections.
    depth : (N,) float64
        Signed camera-frame Z, including negative depths behind the camera.
    valid : (N,) bool
        Finite projection and Z > EPS. Image bounds are not part of this mask.

    Students implement the world-to-camera transform, calibrated projection,
    perspective division, and positive-depth mask. Do not round or clip pixels.
    """
    points_world = points_array(points_world, 3, "points_world")
    K = camera_intrinsics(K)
    R = rotation_matrix(R)
    C = finite_matrix(C, (3,), "C")
    pixels = np.full((len(points_world), 2), np.nan, dtype=np.float64)
    depth = np.full(len(points_world), np.nan, dtype=np.float64)
    valid = np.zeros(len(points_world), dtype=bool)

    # STUDENT BEGIN 1.1
    # world -> camera: Xc = R (Xw - C); rows are points, so use (Xw - C) @ R.T
    Xc = (points_world - C) @ R.T
    depth = Xc[:, 2].copy()                      # signed camera-frame Z
    # camera -> homogeneous image: lambda * x = K Xc
    xh = Xc @ K.T
    # valid = finite and strictly in front of the camera (Z > EPS)
    valid = np.isfinite(xh).all(axis=1) & np.isfinite(depth) & (depth > EPS)
    # perspective division only where valid; other pixels stay NaN
    pixels[valid] = xh[valid, :2] / xh[valid, 2:3]
    # STUDENT END 1.1
    return pixels, depth, valid


def fundamental_from_pose(K1, K2, R, t):
    """Construct a fundamental matrix from the known relative camera pose.

    Parameters
    ----------
    K1, K2 : (3, 3) arrays
        Camera intrinsics in pixels.
    R : (3, 3) array
        Camera-1 directions rotated into camera-2 directions.
    t : (3,) array
        Camera 2's center expressed in camera 1, in meters. The convention is
        X2 = R (X1 - t), so this is NOT the additive translation column.

    Returns
    -------
    F : (3, 3) float64
        Fundamental matrix with Frobenius norm 1. Pixel points obey
        x2.T @ F @ x1 = 0. A global change of sign is equivalent.

    Students build [t]_cross, compute E = R [t]_cross, convert with the two
    intrinsic matrices, and normalize. No image matching or pose fitting occurs.
    """
    K1 = camera_intrinsics(K1, "K1")
    K2 = camera_intrinsics(K2, "K2")
    R = rotation_matrix(R)
    t = finite_matrix(t, (3,), "t")
    if np.linalg.norm(t) <= EPS:
        raise ValueError("epipolar geometry needs a nonzero camera baseline")

    # STUDENT BEGIN 1.2
    # cross-product matrix [t]_x, so that [t]_x @ v = t x v
    tx = np.array([[0.0, -t[2], t[1]],
                   [t[2], 0.0, -t[0]],
                   [-t[1], t[0], 0.0]])
    E = R @ tx                                   # essential matrix, X2 = R (X1 - t)
    # pixel coordinates: F = K2^-T E K1^-1
    F = np.linalg.inv(K2).T @ E @ np.linalg.inv(K1)
    F = F / np.linalg.norm(F)                    # Frobenius norm 1
    # STUDENT END 1.2
    return F


def triangulate_linear(pixels1, pixels2, P1, P2):
    """Triangulate supplied corresponding pixels with a four-row linear system.

    Parameters
    ----------
    pixels1, pixels2 : (N, 2) arrays
        Corresponding floating-point (u, v) locations.
    P1, P2 : (3, 4) arrays
        Camera matrices K[R|-RC], using the same world frame. Their third rows
        produce signed camera-frame depth; they must not carry arbitrary signs.

    Returns
    -------
    points_world : (N, 3) float64
        Reconstructed points in the common frame of P1/P2; NaN when invalid.
    valid : (N,) bool
        Finite points whose homogeneous scale |w| exceeds EPS, with positive
        depth in both cameras. |w| <= EPS is a point at infinity. This is not
        an uncertainty or correspondence-quality score.

    Students assemble A, use NumPy SVD, select Vh[-1], divide by its fourth
    component w only when |w| > EPS (Vh[-1] has unit length, and at infinity
    w is round-off, usually not exactly zero), and use the supplied predicate
    positive_depth_in_both. The match loop and storage are provided.
    Ready-made triangulation functions are forbidden.
    """
    pixels1 = points_array(pixels1, 2, "pixels1")
    pixels2 = points_array(pixels2, 2, "pixels2")
    if pixels1.shape != pixels2.shape:
        raise ValueError("correspondence arrays must have the same shape")
    P1 = finite_matrix(P1, (3, 4), "P1")
    P2 = finite_matrix(P2, (3, 4), "P2")
    points_world = np.full((len(pixels1), 3), np.nan, dtype=np.float64)
    valid = np.zeros(len(pixels1), dtype=bool)
    for i, ((u1, v1), (u2, v2)) in enumerate(zip(pixels1, pixels2)):
        if not np.isfinite([u1, v1, u2, v2]).all():
            continue
        # STUDENT BEGIN 1.3
        # two rows per view: (v p3 - p2) Xh = 0 and (p1 - u p3) Xh = 0
        A = np.vstack([v1 * P1[2] - P1[1],
                       P1[0] - u1 * P1[2],
                       v2 * P2[2] - P2[1],
                       P2[0] - u2 * P2[2]])
        # solve A Xh = 0: right singular vector of the smallest singular value
        Xh = np.linalg.svd(A)[2][-1]
        w = Xh[3]
        if abs(w) <= EPS:                        # point at infinity -> invalid
            continue
        X = Xh[:3] / w
        if np.isfinite(X).all() and positive_depth_in_both(X, P1, P2):
            points_world[i] = X
            valid[i] = True
        # STUDENT END 1.3
    return points_world, valid
