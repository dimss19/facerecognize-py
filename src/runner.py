import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from . import evaluator
from .adapters.arcface_onnx import ArcFaceOnnxEmbedder
from .adapters.minifasnet import MiniFASNetV2
from .adapters.scrfd import SCRFDDetector
from .aligner import align, pick_best_face

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _cache_key(pipeline: str, path: Path) -> str:
    st = path.stat()
    return hashlib.sha256(f"{pipeline}|{path}|{st.st_mtime_ns}|{st.st_size}".encode()).hexdigest()[:32]


def _embed_cached(cache_dir: Path, pipeline: str, path: Path, compute) -> np.ndarray:
    f = cache_dir / f"{_cache_key(pipeline, path)}.npy"
    if f.exists():
        return np.load(f)
    vec = compute()
    if vec is None:
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(f, vec)
    return vec


def benchmark_pipeline(detector, liveness, embedder, genuine_root: Path, spoof_root: Path,
                       cache_dir: Path, pipeline: str, min_score: float = 0.5) -> dict:
    """Returns summary dict + raw scores. Skips (and counts) no-face / low-score images."""
    embeddings: dict[str, list[np.ndarray]] = {}
    skipped, times_ms = 0, []

    def process(path: Path):
        img = cv2.imread(str(path))
        if img is None:
            return None
        t0 = time.perf_counter()
        det = pick_best_face(detector.detect(img), min_score)
        if det is None:
            return None
        if liveness:
            liveness.predict(img, det["bbox"])  # genuine set: exercise liveness, result unused
        vec = embedder.embed(align(img, det["landmarks"]))
        times_ms.append((time.perf_counter() - t0) * 1000)
        return vec

    for person_dir in sorted(p for p in genuine_root.iterdir() if p.is_dir()):
        vecs = []
        for path in sorted(person_dir.iterdir()):
            if path.suffix.lower() not in IMG_EXTS:
                continue
            r = _embed_cached(cache_dir, pipeline, path, lambda p=path: process(p))
            if r is None:
                skipped += 1
            else:
                vecs.append(r)
        if vecs:
            embeddings[person_dir.name] = vecs

    spoof_scores, spoof_labels = [], []
    if liveness and spoof_root.exists():
        for path in sorted(spoof_root.rglob("*")):
            if path.suffix.lower() not in IMG_EXTS:
                continue
            img = cv2.imread(str(path))
            if img is None:
                continue
            det = pick_best_face(detector.detect(img), min_score)
            if det is None:
                continue
            spoof_scores.append(liveness.predict(img, det["bbox"])["spoof_score"])
            spoof_labels.append(True)

    genuine, impostor = evaluator.pair_scores(embeddings)
    eer_val, eer_thr = evaluator.eer(genuine, impostor) if len(genuine) and len(impostor) else (None, None)
    apcer, bpcer = evaluator.apcer_bpcer(spoof_scores, spoof_labels)
    summary = {
        "pipeline": pipeline,
        "n_persons": len(embeddings),
        "n_embeddings": int(sum(len(v) for v in embeddings.values())),
        "n_pairs_genuine": int(len(genuine)), "n_pairs_impostor": int(len(impostor)),
        "n_skipped_no_face": skipped,
        "n_spoof": len(spoof_scores),
        "EER": eer_val, "EER_threshold": eer_thr,
        "TAR_at_FAR_0.001": evaluator.tar_at_far(genuine, impostor, 0.001) if len(genuine) else None,
        "APCER": apcer, "BPCER": bpcer,
        **evaluator.timing_stats(times_ms),
    }
    return {"summary": summary, "genuine": genuine, "impostor": impostor,
            "table": evaluator.metrics_table(genuine, impostor)}



def warmup(fn, image: np.ndarray, runs: int = 5):
    for _ in range(runs):
        fn(image)


def build_pipeline(cfg: dict, root: Path = Path(".")):
    """Path model relatif ke folder config (root), bukan cwd terminal."""
    def p(s):
        return str(Path(s)) if Path(s).is_absolute() else str(root / s)
    detector = SCRFDDetector(p(cfg["detector"]["model"]), input_size=cfg["detector"].get("input_size", 640),
                             score_threshold=cfg["detector"].get("score_threshold", 0.5))
    live_cfg = cfg.get("liveness") or {}
    live_path = p(live_cfg["model"]) if live_cfg.get("model") else None
    liveness = MiniFASNetV2(live_path, input_size=live_cfg.get("input_size", 80),
                            crop_scale=live_cfg.get("crop_scale", 2.7),
                            threshold=live_cfg.get("threshold", 0.5)) if live_path and Path(live_path).exists() else None
    embedder = ArcFaceOnnxEmbedder(p(cfg["embedder"]["model"]))
    return detector, liveness, embedder


def plot_roc(results: list[dict], out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6, 5))
    for r in results:
        t = r["table"]
        plt.plot([x["FAR"] for x in t], [x["TAR"] for x in t], label=r["summary"]["pipeline"])
    plt.xscale("log"); plt.xlabel("FAR"); plt.ylabel("TAR"); plt.title("ROC")
    plt.axvline(0.001, color="gray", ls="--"); plt.legend(); plt.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out)


def main():
    ap = argparse.ArgumentParser(description="Face recognition benchmark")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    root = Path(args.config).parent
    ds = cfg["dataset"]
    genuine_root, spoof_root = root / ds["genuine"], root / ds["spoof"]
    out_dir = root / cfg.get("output_dir", "results")
    cache_dir = out_dir / "cache"
    results = []
    for pcfg in cfg["pipelines"]:
        detector, liveness, embedder = build_pipeline(pcfg, root)
        sample = next(iter(genuine_root.rglob("*.jpg")), None)
        if sample is not None and (img := cv2.imread(str(sample))) is not None:
            warmup(lambda im: embedder.embed(align(im, _dummy_lm(im))), img,
                   cfg.get("warmup_runs", 5))
        res = benchmark_pipeline(detector, liveness, embedder, genuine_root, spoof_root,
                                 cache_dir, pcfg["name"],
                                 min_score=pcfg["detector"].get("score_threshold", 0.5))
        results.append(res)
        print(json.dumps(res["summary"], indent=2))
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary.json", "w") as f:
        json.dump([r["summary"] for r in results], f, indent=2)
    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]["summary"]))
        w.writeheader(); [w.writerow(r["summary"]) for r in results]
    plot_roc(results, out_dir / "roc.png")


def _dummy_lm(img):
    h, w = img.shape[:2]
    return np.array([[.3, .4], [.7, .4], [.5, .55], [.35, .75], [.65, .75]], dtype=np.float32) * [w, h]


if __name__ == "__main__":
    main()
