import cv2
import numpy as np
import onnxruntime as ort

from ..interfaces import FaceEmbedder


def l2_normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).ravel()
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("zero embedding vector")
    return (v / n).astype(np.float32)


class ArcFaceOnnxEmbedder(FaceEmbedder):
    def __init__(self, model_path: str, providers=("CPUExecutionProvider",)):
        self.session = ort.InferenceSession(model_path, providers=list(providers))
        self.input_name = self.session.get_inputs()[0].name

    def embed(self, aligned_112x112_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(aligned_112x112_bgr, cv2.COLOR_BGR2RGB)
        x = ((rgb.astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)[None]
        out = self.session.run(None, {self.input_name: x.astype(np.float32)})[0]
        return l2_normalize(out)
