import cv2
import numpy as np
import onnxruntime as ort

from ..interfaces import FaceDetector

# shortcut: standard SCRFD (500M/2.5G etc., strides 8/16/32, 2 anchors/level).
# Upgrade if a model uses different strides/anchors: pass strides/num_anchors in config.


class SCRFDDetector(FaceDetector):
    def __init__(self, model_path: str, input_size: int = 640, score_threshold: float = 0.5,
                 nms_threshold: float = 0.4, strides=(8, 16, 32), num_anchors: int = 2,
                 providers=("CPUExecutionProvider",)):
        self.session = ort.InferenceSession(model_path, providers=list(providers))
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = input_size
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.strides = strides
        self.num_anchors = num_anchors

    def detect(self, image_bgr: np.ndarray) -> list[dict]:
        h, w = image_bgr.shape[:2]
        blob = cv2.resize(image_bgr, (self.input_size, self.input_size))
        # SCRFD expects (x-127.5)/128, BGR kept, NCHW (verified vs det_500m.onnx)
        blob = ((blob.astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)[None]
        names = [o.name for o in self.session.get_outputs()]
        outs = self.session.run(None, {self.input_name: blob})
        by_name = dict(zip(names, outs))
        dets = self._decode(by_name, outs)
        if not dets:
            return []
        sx, sy = w / self.input_size, h / self.input_size
        for d in dets:
            x1, y1, x2, y2 = d["bbox"]
            d["bbox"] = [x1 * sx, y1 * sy, x2 * sx, y2 * sy]
            d["landmarks"] = d["landmarks"] * np.array([sx, sy], dtype=np.float32)
        return self._nms(dets)

    def _decode(self, by_name: dict, outs: list) -> list[dict]:
        dets = []
        for i, stride in enumerate(self.strides):
            hm = self.input_size // stride
            # Real SCRFD exports group by kind: [score x3, bbox x3, kps x3]
            # (verified shapes vs det_500m.onnx). Named outputs still handled by _pick.
            n = len(self.strides)
            if len(outs) == 3 * n:
                score, bbox, kps = outs[i], outs[n + i], outs[2 * n + i]
            else:
                score = _pick(by_name, outs, i, ("score", "cls"), 3 * i)
                bbox = _pick(by_name, outs, i, ("bbox", "box", "reg"), 3 * i + 1)
                kps = _pick(by_name, outs, i, ("kps", "landmark"), 3 * i + 2)
            if score is None or bbox is None:
                continue
            score = np.asarray(score, dtype=np.float32).ravel()
            bbox = np.asarray(bbox, dtype=np.float32).reshape(-1, 4) * stride
            kps_arr = (np.asarray(kps, dtype=np.float32).reshape(-1, 10) * stride
                       if kps is not None else None)
            centers = _anchor_centers(hm, stride, self.num_anchors)  # (N,2)
            n_max = min(len(centers), len(bbox), len(kps_arr) if kps_arr is not None else len(bbox))
            keep = np.where(score[:n_max] > self.score_threshold)[0]
            for idx in keep:
                cx, cy = centers[idx]
                dx1, dy1, dx2, dy2 = bbox[idx]
                lm = (kps_arr[idx].reshape(5, 2) + [cx, cy]) if kps_arr is not None \
                    else np.zeros((5, 2), dtype=np.float32)
                dets.append({"bbox": [float(cx - dx1), float(cy - dy1),
                                      float(cx + dx2), float(cy + dy2)],
                             "score": float(score[idx]), "landmarks": lm})
        return dets

    def _nms(self, dets: list[dict]) -> list[dict]:
        if not dets:
            return dets
        # cv2.dnn.NMSBoxes expects [x, y, width, height] — kirim xyxy apa adanya
        # terbukti menekan deteksi valid yang jauh dari origin (audit 2026-12-24).
        boxes = [[x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]
                 for x1, y1, x2, y2 in (d["bbox"] for d in dets)]
        scores = np.array([d["score"] for d in dets], dtype=np.float32)
        idx = cv2.dnn.NMSBoxes(boxes, scores.tolist(),
                               self.score_threshold, self.nms_threshold)
        keep = np.ravel(idx).astype(int) if len(idx) else []
        return [dets[i] for i in keep]


def _anchor_centers(hm: int, stride: int, num_anchors: int) -> np.ndarray:
    ys, xs = np.mgrid[0:hm, 0:hm]
    centers = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32) * stride
    if num_anchors > 1:
        centers = np.repeat(centers, num_anchors, axis=0)
    return centers


def _pick(by_name: dict, outs: list, level: int, keys: tuple, pos: int):
    for name, arr in by_name.items():
        low = name.lower()
        if any(k in low for k in keys) and (str(level) in low or True) and arr is not None:
            # Named outputs are ordered per level; match by position among same-kind names.
            same = [n for n in by_name if any(k in n.lower() for k in keys)]
            if same.index(name) == level:
                return arr
    return outs[pos] if pos < len(outs) else None
