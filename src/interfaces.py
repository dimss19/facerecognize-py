from abc import ABC, abstractmethod

import numpy as np


class FaceDetector(ABC):
    @abstractmethod
    def detect(self, image_bgr: np.ndarray) -> list[dict]:
        """[{"bbox": [x1,y1,x2,y2], "score": float, "landmarks": np.ndarray(5,2)}]"""


class LivenessDetector(ABC):
    @abstractmethod
    def predict(self, image_bgr: np.ndarray, bbox: list) -> dict:
        """{"is_live": bool, "spoof_score": float}"""


class FaceEmbedder(ABC):
    @abstractmethod
    def embed(self, aligned_112x112_bgr: np.ndarray) -> np.ndarray:
        """L2-normalized 1D float32 vector."""
