"""Loader modular: reuse adapter PRD, jangan tulis ulang decode SCRFD/preprocessing."""
import numpy as np

from .adapters.arcface_onnx import ArcFaceOnnxEmbedder
from .adapters.minifasnet import MiniFASNetV2
from .adapters.scrfd import SCRFDDetector
from .aligner import align, pick_best_face


class FaceEngine:
    def __init__(self, detector_path: str, embedder_path: str, liveness_path: str | None = None,
                 score_threshold: float = 0.5):
        self.detector = SCRFDDetector(detector_path)
        self.embedder = ArcFaceOnnxEmbedder(embedder_path)
        self.liveness = MiniFASNetV2(liveness_path) if liveness_path else None
        self.score_threshold = score_threshold

    def detect_best(self, image_bgr: np.ndarray) -> dict | None:
        return pick_best_face(self.detector.detect(image_bgr), self.score_threshold)

    def embed_face(self, image_bgr: np.ndarray, det: dict) -> np.ndarray:
        """Guardrail: 5-point Umeyama align 112x112 -> embedder (RGB, (x-127.5)/128, NCHW, L2)."""
        return self.embedder.embed(align(image_bgr, det["landmarks"]))

    def is_live(self, image_bgr: np.ndarray, det: dict) -> bool:
        return True if self.liveness is None else self.liveness.predict(image_bgr, det["bbox"])["is_live"]


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))  # both L2-normalized
