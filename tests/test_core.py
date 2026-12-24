import numpy as np

from src import evaluator
from src.adapters.arcface_onnx import l2_normalize
from src.aligner import ARCFACE_REF, align, pick_best_face


def test_align_shape_and_landmarks():
    img = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
    out = align(img, ARCFACE_REF * (200 / 112.0) + 20)
    assert out.shape == (112, 112, 3)


def test_pick_best_face_filters_low_score_and_prefers_big():
    dets = [
        {"bbox": [0, 0, 10, 10], "score": 0.99, "landmarks": None},
        {"bbox": [0, 0, 100, 100], "score": 0.6, "landmarks": None},
        {"bbox": [0, 0, 500, 500], "score": 0.4, "landmarks": None},
    ]
    assert pick_best_face(dets)["bbox"] == [0, 0, 100, 100]
    assert pick_best_face(dets, min_score=1.1) is None


def test_l2_normalize():
    v = l2_normalize(np.array([3.0, 4.0]))
    assert abs(np.linalg.norm(v) - 1.0) < 1e-6


def test_evaluator_separable():
    rng = np.random.default_rng(0)
    emb = {}
    for p in range(3):
        base = np.eye(4)[p].astype(np.float32)
        emb[f"p{p}"] = [l2_normalize(base + rng.normal(0, 0.01, 4).astype(np.float32))
                        for _ in range(4)]
    g, i = evaluator.pair_scores(emb)
    assert len(g) == 3 * 6 and len(i) == 3 * 16
    rate, _ = evaluator.eer(g, i)
    assert rate < 0.01
    assert evaluator.tar_at_far(g, i, 0.001) > 0.99
    apcer, bpcer = evaluator.apcer_bpcer([0.9, 0.1, 0.8], [True, True, False])
    assert (apcer, bpcer) == (0.5, 1.0)


def test_storage_match_and_log(tmp_path=None):
    import tempfile
    from pathlib import Path
    from src import storage
    storage.DATA_DIR = Path(tempfile.mkdtemp())
    storage.EMB_FILE = storage.DATA_DIR / "embeddings.json"
    storage.LOG_FILE = storage.DATA_DIR / "attendance_log.json"
    a = l2_normalize(np.array([1.0, 0.0], dtype=np.float32))
    b = l2_normalize(np.array([0.0, 1.0], dtype=np.float32))
    storage.save_embedding("Alice", a)
    storage.save_embedding("Bob", b)
    name, score = storage.match(a, storage.load_embeddings(), 0.5)
    assert name == "Alice" and score > 0.99
    name, score = storage.match(l2_normalize(np.array([1.0, 1.0], dtype=np.float32)),
                                  storage.load_embeddings(), 0.99)
    assert name is None
    storage.append_log("Alice", score)
    assert storage.load_log()[0]["name"] == "Alice"


def test_scrfd_grouped_output_decode():
    # Regression: det_500m.onnx outputs are grouped [score x3, bbox x3, kps x3]
    from src.adapters.scrfd import SCRFDDetector
    d = object.__new__(SCRFDDetector)
    d.input_size, d.score_threshold, d.strides, d.num_anchors = 64, 0.5, (8, 16, 32), 2
    outs = []
    for stride in (8, 16, 32):  # scores
        a = np.zeros(((64 // stride) ** 2 * 2, 1), dtype=np.float32)
        if stride == 32:
            a[0, 0] = 0.9
        outs.append(a)
    for stride in (8, 16, 32):  # bboxes (distances left/top/right/bottom)
        outs.append(np.tile(np.array([[1, 1, 1, 1]], dtype=np.float32),
                            ((64 // stride) ** 2 * 2, 1)))
    for stride in (8, 16, 32):  # kps offsets
        outs.append(np.zeros(((64 // stride) ** 2 * 2, 10), dtype=np.float32))
    dets = d._decode({}, outs)
    assert len(dets) == 1 and dets[0]["bbox"] == [-32.0, -32.0, 32.0, 32.0]
    assert dets[0]["landmarks"].shape == (5, 2)


def test_minifasnet_batch_layouts():
    from src.adapters.minifasnet import MiniFASNetV2
    crop = np.full((80, 80, 3), 255, dtype=np.uint8)
    assert MiniFASNetV2._make_batch(crop, ["batch", 3, 80, 80]).shape == (1, 3, 80, 80)
    assert MiniFASNetV2._make_batch(crop, ["batch", 3, 80, 80]).max() == 1.0  # /255
    nhwc = MiniFASNetV2._make_batch(crop, ["batch", 80, 80, 3], raw=True)
    assert nhwc.shape == (1, 80, 80, 3) and nhwc.max() == 255.0  # DeepFace: mentah


def test_gui_role_filter_and_presets():
    from src.app_gui import PRESETS, models_by_role
    names = ["det_500m.onnx", "det_10g.onnx", "w600k_mbf.onnx", "w600k_r50.onnx",
             "minifasnetv2.onnx"]
    roles = models_by_role(names)
    assert roles["det"] == ["det_10g.onnx", "det_500m.onnx"]
    assert roles["emb"] == ["w600k_mbf.onnx", "w600k_r50.onnx"]
    assert roles["live"] == ["minifasnetv2.onnx"]
    assert list(PRESETS) == ["Sangat Ringan", "Ringan", "Sedang", "Berat", "Sangat Berat"]
    for det, emb, live in PRESETS.values():
        assert det in roles["det"] and emb in roles["emb"] and live in ("", *roles["live"])


def test_classify_pose_buckets():
    from src.aligner import classify_pose
    base = ARCFACE_REF.copy()
    assert classify_pose(base) == "lurus"
    for idx, delta, want in [(2, (9, 0), "kanan"), (2, (-9, 0), "kiri"),
                             (2, (0, -9), "atas"), (2, (0, 9), "bawah")]:
        lm = base.copy(); lm[idx] += delta
        assert classify_pose(lm * 3) == want, want
    # Nunduk nyata: wajah terforeshortening — mulut naik mendekati hidung, hidung hampir diam.
    # Fitur lama (pitch hidung-mata) tidak bereaksi; rasio mulut-hidung yang turun.
    lm = base.copy(); lm[3] += (0, -14); lm[4] += (0, -14)
    assert classify_pose(lm * 3) == "bawah"
    lm = base.copy(); lm[3] += (0, 10); lm[4] += (0, 10)
    assert classify_pose(lm * 3) == "atas"


def test_audit_regressions():
    # NMS: kotak valid jauh dari origin tidak boleh tertelan (format xywh)
    from src.adapters.scrfd import SCRFDDetector
    d = object.__new__(SCRFDDetector); d.score_threshold, d.nms_threshold = 0.5, 0.4
    dets = [{"bbox": [100, 100, 200, 140], "score": 0.9, "landmarks": None},
            {"bbox": [150, 100, 250, 140], "score": 0.8, "landmarks": None},
            {"bbox": [100, 100, 200, 140], "score": 0.85, "landmarks": None}]
    kept = d._nms(dets)
    assert len(kept) == 2 and kept[0]["score"] == 0.9
    # storage.match melewati baris rusak/dimensi beda alih-alih crash
    from src import storage
    rows = [{"name": "Bad"}, {"name": "WrongDim", "embedding": [0.1] * 512},
            {"name": "Ok", "embedding": [1.0, 0.0]}]
    name, score = storage.match(np.array([1.0, 0.0], np.float32), rows, 0.5)
    assert name == "Ok" and score > 0.99


def test_people_listing_and_delete():
    import tempfile
    from pathlib import Path
    from src import storage
    storage.DATA_DIR = Path(tempfile.mkdtemp())
    storage.EMB_FILE = storage.DATA_DIR / "embeddings.json"
    storage.LOG_FILE = storage.DATA_DIR / "attendance_log.json"
    storage.save_embedding("Alice", np.ones(512, np.float32))
    storage.save_embedding("Alice", np.ones(512, np.float32))
    storage.save_embedding("Bob", np.ones(512, np.float32))
    people = {p["name"]: p for p in storage.list_people()}
    assert people["Alice"]["samples"] == 2 and people["Alice"]["dim"] == 512
    assert people["Alice"]["last_saved"]  # timestamp baru tercatat
    assert storage.delete_person("Alice") == 2
    assert [p["name"] for p in storage.list_people()] == ["Bob"]


def test_enrollment_pacing_dedup_min_samples():
    from src import app_gui
    import tempfile
    from pathlib import Path
    from src import storage
    assert app_gui.COLLECT_PACING == 0.6      # ~0.5-0.7 dtk antar sampel
    assert app_gui.MIN_SAMPLES == 10
    assert app_gui.DEDUP_COSINE == 0.98
    # berhenti butuh semua pose AND >= MIN_SAMPLES sampel unik
    assert not app_gui.collect_done(set(), 0)
    assert not app_gui.collect_done(set(app_gui.POSE_ORDER), 0)
    assert not app_gui.collect_done(set(app_gui.POSE_ORDER), app_gui.MIN_SAMPLES - 1)
    assert app_gui.collect_done(set(app_gui.POSE_ORDER), app_gui.MIN_SAMPLES)
    # dedup cosine >= 0.98 -> duplikat
    storage.DATA_DIR = Path(tempfile.mkdtemp())
    storage.EMB_FILE = storage.DATA_DIR / "embeddings.json"
    storage.LOG_FILE = storage.DATA_DIR / "attendance_log.json"
    v = np.ones(4, dtype=np.float32); v = v / np.linalg.norm(v)
    storage.save_embedding("A", v)
    assert app_gui.is_duplicate("A", v) is True
    w = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    assert app_gui.is_duplicate("A", w) is False
    assert app_gui.is_duplicate("B", v) is False
    bad = [{"name": "A", "embedding": [0.1] * 3}, {"name": "A", "embedding": "x"}]
    assert app_gui.is_duplicate("A", v, bad) is False


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
