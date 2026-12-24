import cv2
import numpy as np

# ArcFace 112x112 reference: [left_eye, right_eye, nose, left_mouth, right_mouth]
ARCFACE_REF = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def align(image_bgr: np.ndarray, landmarks: np.ndarray, size: int = 112) -> np.ndarray:
    """5-point similarity (Umeyama) warp to the ArcFace template. No bbox-resize shortcut."""
    lm = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
    ref = ARCFACE_REF * (size / 112.0)
    m, _ = cv2.estimateAffinePartial2D(lm, ref, method=cv2.LMEDS)
    if m is None:
        raise ValueError("similarity transform failed (degenerate landmarks)")
    return cv2.warpAffine(image_bgr, m, (size, size), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


POSE_ORDER = ("lurus", "kanan", "kiri", "atas", "bawah")
POSE_INSTRUCTIONS = {
    "lurus": "Hadap lurus ke kamera",
    "kanan": "Putar wajah ke kanan layar",
    "kiri": "Putar wajah ke kiri layar",
    "atas": "Dongakkan wajah ke atas",
    "bawah": "Tundukkan wajah ke bawah",
}


def estimate_pose(landmarks: np.ndarray):
    """Proxy yaw/pitch dari geometri 5-titik, dinormalisasi jarak antar-mata.
    Frontal: yaw~0, pitch~0.57 (hidung memang di bawah garis mata)."""
    lm = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
    eye_mid = (lm[0] + lm[1]) / 2
    eye_dist = np.linalg.norm(lm[1] - lm[0]) or 1.0
    return float((lm[2][0] - eye_mid[0]) / eye_dist), float((lm[2][1] - eye_mid[1]) / eye_dist)


def classify_pose(landmarks: np.ndarray) -> str:
    """Satu bucket pose untuk enrollment ala Face ID. Yaw dicek dulu (pitch tak andal saat menoleh).
    Atas/bawah dari rasio mulut-hidung: nunduk -> wajah terforeshortening, mulut naik
    mendekati hidung (rasio frontal ~0.58, nunduk ~0.40). Fitur pitch hidung-mata lama
    jenuh di ~0.67 sehingga threshold bawah 0.72 tak tercapai — akar bug 'bawah tak terisi'."""
    yaw, _pitch = estimate_pose(landmarks)
    if yaw > 0.16:
        return "kanan"
    if yaw < -0.16:
        return "kiri"
    lm = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
    eye_dist = np.linalg.norm(lm[1] - lm[0]) or 1.0
    mouth_mid = (lm[3] + lm[4]) / 2
    lower = float((mouth_mid[1] - lm[2][1]) / eye_dist)
    if lower < 0.47:
        return "bawah"
    if lower > 0.66:
        return "atas"
    return "lurus"


def pick_best_face(detections: list[dict], min_score: float = 0.5) -> dict | None:
    """Largest x highest-confidence face, never silently index 0."""
    cands = [d for d in detections if d["score"] >= min_score]
    if not cands:
        return None

    def rank(d):
        x1, y1, x2, y2 = d["bbox"]
        return max(0.0, x2 - x1) * max(0.0, y2 - y1) * float(d["score"])

    return max(cands, key=rank)
