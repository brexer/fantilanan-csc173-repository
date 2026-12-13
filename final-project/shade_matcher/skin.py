"""Find facial skin with MediaPipe Face Landmarker and summarize its color in Lab."""
from pathlib import Path
import cv2
import numpy as np
from sklearn.cluster import KMeans
from .colors import rgb01_to_lab

# Face-mesh landmark indices outlining skin patches (478-point MediaPipe mesh).
# Cheeks and forehead avoid eyes, brows, lips, nostrils and most hair.
REGIONS = {
    "forehead": [109, 10, 338, 337, 336, 9, 107, 108],
    "left_cheek": [116, 117, 118, 101, 205, 187, 123],
    "right_cheek": [345, 346, 347, 330, 425, 411, 352],
}


class FaceSkinExtractor:
    def __init__(self, model_path="models/face_landmarker.task"):
        from mediapipe.tasks.python.core.base_options import BaseOptions
        from mediapipe.tasks.python import vision
        if not Path(model_path).exists():
            raise FileNotFoundError(f"{model_path} missing; run scripts/download_data.py")
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)), num_faces=1)
        self._landmarker = vision.FaceLandmarker.create_from_options(opts)

    def close(self):
        """Release the model. Call when done to avoid noisy errors at exit."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def landmarks(self, rgb_uint8):
        import mediapipe as mp
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_uint8))
        res = self._landmarker.detect(img)
        if not res.face_landmarks:
            return None
        h, w = rgb_uint8.shape[:2]
        return np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]])

    def masks(self, rgb_uint8):
        """Dict of skin / sclera / background masks, or None if no face found."""
        from .regions import region_masks
        pts = self.landmarks(rgb_uint8)
        return None if pts is None else region_masks(pts, rgb_uint8.shape)

    def skin_mask(self, rgb_uint8, regions=("forehead", "left_cheek", "right_cheek")):
        """Boolean HxW mask of the chosen regions, or None if no face found."""
        pts = self.landmarks(rgb_uint8)
        if pts is None:
            return None
        mask = np.zeros(rgb_uint8.shape[:2], np.uint8)
        for r in regions:
            poly = np.round(pts[REGIONS[r]]).astype(np.int32)
            cv2.fillPoly(mask, [cv2.convexHull(poly)], 1)
        return mask.astype(bool)


def gray_world(rgb01):
    """Simple color constancy: scale channels so their means are equal."""
    means = rgb01.reshape(-1, 3).mean(axis=0)
    gain = means.mean() / np.maximum(means, 1e-6)
    return np.clip(rgb01 * gain, 0, 1)


def skin_color_lab(rgb01, mask, method="median", trim=(10, 90), k=3, seed=0):
    """Summarize skin pixels to one Lab color.

    trim: drop pixels outside these L* percentiles (shadows, specular highlights).
    method: "median" (per-channel median) or "kmeans" (center of largest cluster).
    """
    lab = rgb01_to_lab(rgb01[mask])
    if len(lab) < 50:
        raise ValueError(f"only {len(lab)} skin pixels; face too small or mask failed")
    lo, hi = np.percentile(lab[:, 0], trim)
    lab = lab[(lab[:, 0] >= lo) & (lab[:, 0] <= hi)]
    if method == "median":
        return np.median(lab, axis=0)
    if method == "kmeans":
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(lab)
        biggest = np.bincount(km.labels_).argmax()
        return km.cluster_centers_[biggest]
    raise ValueError(method)


def load_rgb01(path, max_side=None):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    if max_side and max(bgr.shape[:2]) > max_side:
        s = max_side / max(bgr.shape[:2])
        bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(float) / 255.0
