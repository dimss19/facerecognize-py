import cv2
import numpy as np
import onnxruntime as ort

from ..interfaces import LivenessDetector


class MiniFASNetV2(LivenessDetector):
    """Crop 2.7x bbox (BGR dipertahankan). Kontrak input/output beda antar export ONNX:
    file DeepFace (serengil) yang terinstall di proyek ini = pixel mentah 0-255 NHWC +
    softmax tertanam di graph. Export PyTorch lain = /255 NCHW + logits.
    Adapter mendeteksi keduanya dari bentuk input dan probe output saat init."""

    def __init__(self, model_path: str, input_size: int = 80, crop_scale: float = 2.7,
                 threshold: float = 0.5, real_index: int = 1,
                 providers=("CPUExecutionProvider",)):
        self.session = ort.InferenceSession(model_path, providers=list(providers))
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = input_size
        self.crop_scale = crop_scale
        self.threshold = threshold
        self.real_index = real_index
        probe = self._make_batch(np.full((input_size, input_size, 3), 128, np.uint8),
                                 self.session.get_inputs()[0].shape, raw=True)
        out = np.asarray(self.session.run(None, {self.input_name: probe})[0]).ravel()
        self._baked_probs = bool(np.all(out >= -0.01) and np.all(out <= 1.01)
                                 and abs(out.sum() - 1.0) < 0.05)

    def _crop(self, image_bgr: np.ndarray, bbox) -> np.ndarray:
        # Mengikuti FasNetUtils.crop DeepFace: kotak persegi panjang diperbesar crop_scale
        # lalu DIGESER agar muat frame (bukan di-clamp squashed).
        h, w = image_bgr.shape[:2]
        x1, y1, x2, y2 = (float(v) for v in bbox[:4])
        box_w, box_h = max(1.0, x2 - x1), max(1.0, y2 - y1)
        scale = min((h - 1) / box_h, (w - 1) / box_w, self.crop_scale)
        new_w, new_h = box_w * scale, box_h * scale
        cx, cy = x1 + box_w / 2, y1 + box_h / 2
        lt_x, lt_y = cx - new_w / 2, cy - new_h / 2
        rb_x, rb_y = cx + new_w / 2, cy + new_h / 2
        if lt_x < 0:
            rb_x -= lt_x; lt_x = 0
        if lt_y < 0:
            rb_y -= lt_y; lt_y = 0
        if rb_x > w - 1:
            lt_x -= rb_x - (w - 1); rb_x = w - 1
        if rb_y > h - 1:
            lt_y -= rb_y - (h - 1); rb_y = h - 1
        crop = image_bgr[int(lt_y):int(rb_y) + 1, int(lt_x):int(rb_x) + 1]
        return cv2.resize(crop, (self.input_size, self.input_size))

    @staticmethod
    def _make_batch(crop: np.ndarray, in_shape, raw: bool = False) -> np.ndarray:
        """raw=True: pixel 0-255 apa adanya (graph DeepFace). False: /255 (export PyTorch)."""
        x = crop.astype(np.float32) if raw else crop.astype(np.float32) / 255.0
        if len(in_shape) == 4 and in_shape[1] == x.shape[0]:  # NHWC: [batch,H,W,3]
            return x[None]
        return x.transpose(2, 0, 1)[None]  # NCHW

    def predict(self, image_bgr: np.ndarray, bbox: list) -> dict:
        crop = self._crop(image_bgr, bbox)  # BGR kept
        x = self._make_batch(crop, self.session.get_inputs()[0].shape, raw=self._baked_probs)
        out = np.asarray(self.session.run(None, {self.input_name: x})[0]).ravel()
        if self._baked_probs:
            probs = out
        else:
            e = np.exp(out - out.max())
            probs = e / e.sum()
        p_real = float(probs[self.real_index])
        return {"is_live": p_real >= self.threshold, "spoof_score": 1.0 - p_real}
