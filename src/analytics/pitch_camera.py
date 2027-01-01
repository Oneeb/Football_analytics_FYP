"""
pitch_camera.py
---------------
Finds where the broadcast camera is pointing in every frame, so that a position in the
image can be turned into a position on the pitch in metres.

The camera stands still and only pans, tilts and zooms. One camera position is shared by
the whole clip; pan, tilt, roll and focal length are found for each frame by
  1. following background points from the previous frame (optical flow), and
  2. pulling the known pitch markings onto the white lines seen in the image.

Pitch axes, in metres: X along the pitch (0 = halfway line), Y across it (0 = centre spot,
positive towards the camera), Z up. A 105 x 68 m pitch is assumed; the centre circle and
the penalty areas have the same size on every pitch.
"""

import cv2
import numpy as np

LENGTH, WIDTH = 105.0, 68.0


def pitch_markings(length=LENGTH, width=WIDTH, step=0.5):
    """Points on the pitch markings and their direction: two (N, 3) arrays."""
    L, W = length / 2, width / 2
    segments = [((0, -W), (0, W)), ((-L, -W), (L, -W)), ((-L, W), (L, W))]
    for s in (-1, 1):
        g = s * L
        segments.append(((g, -W), (g, W)))
        for depth, half in ((16.5, 20.16), (5.5, 9.16)):
            f = s * (L - depth)
            segments += [((g, -half), (f, -half)), ((g, half), (f, half)), ((f, -half), (f, half))]
    pts, dirs = [], []
    for a, b in segments:
        a, b = np.array(a, float), np.array(b, float)
        n = max(2, round(np.linalg.norm(b - a) / step))
        t = (np.arange(n) + 0.5) / n
        pts.append(a + t[:, None] * (b - a))
        dirs.append(np.repeat([(b - a) / np.linalg.norm(b - a)], n, 0))
    half_arc = np.arccos(5.5 / 9.15)
    for cx, a0, a1 in ((0, 0, 2 * np.pi), (-L + 11, -half_arc, half_arc),
                       (L - 11, np.pi - half_arc, np.pi + half_arc)):
        a = np.linspace(a0, a1, int(9.15 * (a1 - a0) / step))
        pts.append(np.c_[cx + 9.15 * np.cos(a), 9.15 * np.sin(a)])
        dirs.append(np.c_[-np.sin(a), np.cos(a)])
    pts, dirs = np.vstack(pts), np.vstack(dirs)
    zero = np.zeros((len(pts), 1))
    return np.hstack([pts, zero]), np.hstack([dirs, zero])


def rotation(pan, tilt, roll):
    """World -> camera rotation. pan 0 looks straight across the pitch, tilt > 0 looks down."""
    cp, sp, ct, st, cr, sr = (f(v) for v in (pan, tilt, roll) for f in (np.cos, np.sin))
    right = np.array([cp, sp, 0.0])
    ahead = np.array([sp * ct, -cp * ct, -st])
    down = np.cross(right, ahead)        # X right, Y towards the camera, Z up is left-handed
    return np.array([[cr, sr, 0], [-sr, cr, 0], [0, 0, 1]]) @ np.array([right, down, ahead])


class Camera:
    """view = [pan, tilt, roll, log(focal length in pixels)]; bend = lens distortion"""

    def __init__(self, position, view, size, bend=0.0):
        self.bend = bend
        self.position, self.view = np.asarray(position, float), np.asarray(view, float)
        self.centre = np.array(size, float) / 2

    def project(self, points):
        p = (points - self.position) @ rotation(*self.view[:3]).T
        z = np.where(p[:, 2] > 0.1, p[:, 2], np.nan)
        q = p[:, :2] / z[:, None] * np.exp(self.view[3])
        r2 = np.minimum((q ** 2).sum(1), 4e6) / self.centre[0] ** 2
        return q * (1 + self.bend * r2)[:, None] + self.centre

    def rays(self, pixels):
        seen = pixels - self.centre
        q = seen
        for _ in range(4):
            q = seen / (1 + self.bend * (q ** 2).sum(1) / self.centre[0] ** 2)[:, None]
        d = np.c_[q / np.exp(self.view[3]), np.ones(len(pixels))]
        return d @ rotation(*self.view[:3])

    def to_pitch(self, pixels):
        """Image points that are on the ground -> pitch (X, Y) in metres."""
        d = self.rays(np.atleast_2d(np.asarray(pixels, float)))
        t = np.where(d[:, 2] < -1e-6, -self.position[2] / np.minimum(d[:, 2], -1e-6), np.nan)
        return self.position[:2] + t[:, None] * d[:, :2]


def line_offsets(gray, camera, pts, dirs, boxes, reach):
    """Distance in pixels from each projected marking point to the white line next to it.
    Returns the indices of usable points, their image normals and the offsets."""
    h, w = gray.shape
    a, b = camera.project(pts), camera.project(pts + 0.05 * dirs)
    with np.errstate(invalid="ignore"):
        ok = ((a[:, 0] > reach + 14) & (a[:, 0] < w - reach - 14)
              & (a[:, 1] > reach + 14) & (a[:, 1] < h - reach - 14))
    for x1, y1, x2, y2 in boxes:
        ok &= ~((a[:, 0] > x1 - 6) & (a[:, 0] < x2 + 6) & (a[:, 1] > y1 - 6) & (a[:, 1] < y2 + 6))
    idx = np.flatnonzero(ok)
    if not len(idx):
        return idx, np.zeros((0, 2)), np.zeros(0)
    a, t = a[idx], b[idx] - a[idx]
    normal = np.c_[-t[:, 1], t[:, 0]] / np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
    # width in pixels of a 12 cm line, which sets where to look for grass on both sides
    side = np.cross(np.array([0, 0, 1.0]), dirs[idx])
    width = np.linalg.norm(camera.project(pts[idx] + 0.12 * side) - a, axis=1)
    gap = np.clip(width * 1.2 + 1.5, 3, 12)
    s = np.arange(-reach, reach + 1.0)

    def sample(offset):
        q = a[:, None] + offset[..., None] * normal[:, None]
        return cv2.remap(gray, q[..., 0].astype(np.float32), q[..., 1].astype(np.float32), cv2.INTER_LINEAR)
    base = np.repeat(s[None], len(a), 0)
    mid = sample(base)
    score = np.minimum(mid - sample(base - gap[:, None]), mid - sample(base + gap[:, None]))
    score -= 0.15 * np.abs(s)                       # prefer the nearest line
    best = score.argmax(1)
    strong = score[np.arange(len(a)), best] > 5
    # middle of the bright stripe instead of its brightest pixel
    near = np.abs(s[None] - s[best][:, None]) <= gap[:, None]
    weight = np.clip(score, 0, None) * near
    offset = (weight * s).sum(1) / np.maximum(weight.sum(1), 1e-9)
    return idx[strong], normal[strong], offset[strong]


def solve(residual, x, prior, rounds):
    """Small robust Gauss-Newton. residual(x) -> (values, scale); prior = 1/sigma per value."""
    x0 = x.copy()
    eps = 1e-5
    for _ in range(rounds):
        r, scale = residual(x)
        J = np.stack([(residual(x + eps * e)[0] - r) / eps for e in np.eye(len(x))], 1)
        good = np.isfinite(r) & np.isfinite(J).all(1)
        r, J, sc = r[good], J[good], scale[good]
        w = 1 / (sc ** 2 * np.maximum(1, np.abs(r) / (1.5 * sc)))
        A = (J * w[:, None]).T @ J + np.diag(prior ** 2)
        x = x - np.linalg.solve(A, (J * w[:, None]).T @ r + prior ** 2 * (x - x0))
    return x


def fit_view(gray, camera, markings, boxes, flow=None, reaches=(12, 6, 4)):
    """Refine pan, tilt, roll and zoom. Returns (view, median line error px, points used)."""
    pts, dirs = markings
    view = camera.view.copy()
    size, bend = camera.centre * 2, camera.bend
    if flow is not None and len(flow[0]) >= 12:
        rays, seen = flow
        far = camera.position + rays * 100
        view = solve(lambda v: ((Camera(camera.position, v, size, bend).project(far) - seen).ravel(),
                                np.full(2 * len(seen), 0.7)), view, np.array([1, 1, 30, 1.0]), 5)
    for reach in reaches:
        cam = Camera(camera.position, view, size, bend)
        idx, n, off = line_offsets(gray, cam, pts, dirs, boxes, reach)
        if len(idx) < 25:
            continue
        target = cam.project(pts[idx]) + off[:, None] * n
        prior = np.array([200, 200, 300, 60.0])
        view = solve(lambda v: (((Camera(camera.position, v, size, bend).project(pts[idx]) - target) * n).sum(1),
                                np.full(len(idx), 1.0)), view, prior, 4)
    cam = Camera(camera.position, view, size, bend)
    idx, n, off = line_offsets(gray, cam, pts, dirs, boxes, 8)
    return view, (float(np.median(np.abs(off))) if len(off) else np.nan), len(idx)


def follow_points(before, after, boxes):
    """Optical flow of background points between two frames, at half size, in full-size pixels."""
    a, b = (cv2.resize(g, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA).astype(np.uint8)
            for g in (before, after))
    mask = np.full(a.shape, 255, np.uint8)
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(mask, (int(x1 / 2) - 4, int(y1 / 2) - 4), (int(x2 / 2) + 4, int(y2 / 2) + 4), 0, -1)
    p = cv2.goodFeaturesToTrack(a, 500, 0.004, 12, mask=mask)
    if p is None:
        return np.zeros((0, 2)), np.zeros((0, 2))
    q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(21, 21), maxLevel=4)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, winSize=(21, 21), maxLevel=4)
    good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.abs(back - p).max(axis=(1, 2)) < 0.7)
    p, q = p[good, 0], q[good, 0]
    if len(p) >= 12:
        _, inside = cv2.findHomography(p, q, cv2.RANSAC, 1.5)
        if inside is not None:
            p, q = p[inside.ravel() == 1], q[inside.ravel() == 1]
    return p * 2.0 + 0.5, q * 2.0 + 0.5
