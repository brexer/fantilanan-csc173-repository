"""Face regions from MediaPipe Face Landmarker points (478-point mesh with irises).

Regions:
  skin       forehead + both cheeks (the color we want)
  sclera     whites of the eyes (a near-neutral reference for lighting color)
  background everything outside the face oval (scene context)
"""
import cv2
import numpy as np

SKIN = {
    "forehead": [109, 10, 338, 337, 336, 9, 107, 108],
    "left_cheek": [116, 117, 118, 101, 205, 187, 123],
    "right_cheek": [345, 346, 347, 330, 425, 411, 352],
}
EYES = [
    [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
    [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398],
]
IRISES = [list(range(468, 473)), list(range(473, 478))]  # center first, then 4 edge points
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
             400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
             54, 103, 67, 109]


def _poly(mask, pts, convex=True):
    p = np.round(pts).astype(np.int32)
    cv2.fillPoly(mask, [cv2.convexHull(p) if convex else p], 1)


def region_masks(pts, shape, skin_regions=("forehead", "left_cheek", "right_cheek")):
    """pts: (478, 2) pixel coords. Returns dict of boolean HxW masks."""
    h, w = shape[:2]
    out = {}
    m = np.zeros((h, w), np.uint8)
    for r in skin_regions:
        _poly(m, pts[SKIN[r]])
    out["skin"] = m.astype(bool)

    eye = np.zeros((h, w), np.uint8)
    for e in EYES:
        _poly(eye, pts[e], convex=False)
    iris = np.zeros((h, w), np.uint8)
    if len(pts) >= 478:
        for ir in IRISES:
            c = pts[ir[0]]
            r = np.mean(np.linalg.norm(pts[ir[1:]] - c, axis=1)) * 1.15
            cv2.circle(iris, tuple(np.round(c).astype(int)), max(1, int(round(r))), 1, -1)
    out["sclera"] = (eye.astype(bool) & ~iris.astype(bool))

    face = np.zeros((h, w), np.uint8)
    _poly(face, pts[FACE_OVAL])
    face = cv2.dilate(face, np.ones((15, 15), np.uint8))
    out["background"] = ~face.astype(bool)
    return out
