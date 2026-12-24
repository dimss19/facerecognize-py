import json
from datetime import datetime
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
EMB_FILE = DATA_DIR / "embeddings.json"
LOG_FILE = DATA_DIR / "attendance_log.json"


def _load(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return default


def _save(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")  # tulis atomik: crash di tengah tidak mengkorupsi data lama
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_embeddings() -> list[dict]:
    """[{name, embedding:[...]}] — tanpa foto mentah. JSON rusak/bukan list -> []."""
    rows = _load(EMB_FILE, [])
    return rows if isinstance(rows, list) else []


def save_embedding(name: str, embedding: np.ndarray):
    rows = load_embeddings()
    rows.append({"name": name, "embedding": np.asarray(embedding, dtype=np.float32).tolist(),
                 "saved_at": datetime.now().isoformat(timespec="seconds")})
    _save(EMB_FILE, rows)
    return rows


def list_people(rows=None) -> list[dict]:
    """Ringkasan per orang untuk menu Data Wajah: [{name, samples, dim, last_saved}]."""
    out: dict[str, dict] = {}
    for r in (rows if rows is not None else load_embeddings()):
        if not isinstance(r, dict) or "name" not in r:
            continue
        p = out.setdefault(r["name"], {"name": r["name"], "samples": 0, "dim": None, "last_saved": None})
        p["samples"] += 1
        emb = r.get("embedding") or []
        p["dim"] = len(emb)
        if r.get("saved_at"):
            p["last_saved"] = r["saved_at"]
    return [out[k] for k in sorted(out)]


def delete_person(name: str) -> int:
    rows = load_embeddings()
    kept = [r for r in rows if not (isinstance(r, dict) and r.get("name") == name)]
    removed = len(rows) - len(kept)
    if removed:
        _save(EMB_FILE, kept)
    return removed


def match(embedding: np.ndarray, rows: list[dict], threshold: float):
    """Return (best_name, best_score). Kosong: (None, -1)."""
    if not rows:
        return None, -1.0
    best_name, best_score = None, -2.0
    for r in rows:  # lewati baris rusak / dimensi beda (mis. sisa embedder lama) — jangan crash
        try:
            vec = np.asarray(r["embedding"], dtype=np.float32).ravel()
            if vec.shape != np.asarray(embedding).shape:
                continue
            s = float(np.dot(embedding, vec))
        except (KeyError, TypeError, ValueError):
            continue
        if s > best_score:
            best_name, best_score = r["name"], s
    if best_name is None:
        return None, -1.0
    return (best_name if best_score >= threshold else None), best_score


def append_log(name: str, score: float):
    rows = _load(LOG_FILE, [])
    if not isinstance(rows, list):
        rows = []
    entry = {"name": name, "time": datetime.now().isoformat(timespec="seconds"),
             "score": round(float(score), 4)}
    rows.append(entry)
    _save(LOG_FILE, rows)
    return entry


def load_log() -> list[dict]:
    rows = _load(LOG_FILE, [])
    return rows if isinstance(rows, list) else []
