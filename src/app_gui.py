"""GUI absensi wajah. tkinter stdlib (ringan, stabil di Windows) + PIL untuk frame kamera.
Jalankan: .venv\\Scripts\\python.exe -m src.app_gui
"""
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # supaya jalan dua cara: -m src.app_gui ATAU python src\app_gui.py
from src import storage
from src.aligner import POSE_INSTRUCTIONS, POSE_ORDER, align, classify_pose
from src.face_engine import FaceEngine
MODELS_DIR = ROOT / "models"
PREVIEW = (480, 360)


def _onnx_files():
    return sorted(p.name for p in MODELS_DIR.glob("*.onnx")) if MODELS_DIR.exists() else []


def _pick(names, keys):
    for k in keys:
        for n in names:
            if k in n.lower():
                return n
    return names[0] if names else ""


def models_by_role(names):
    """Filter per peran — det_10g tidak boleh muncul di embedder, dst."""
    low = {n: n.lower() for n in names}
    det = [n for n in names if low[n].startswith("det_") or "scrfd" in low[n]]
    live = [n for n in names if any(k in low[n] for k in ("minifas", "spoof", "anti"))]
    emb = [n for n in names if n not in det and n not in live
           and any(k in low[n] for k in ("w600k", "mbf", "arcface", "ghost", "glint", "r50"))]
    return {"det": sorted(det), "emb": sorted(emb), "live": sorted(live)}


# (detektor, embedder, anti-spoof) per tingkat berat. "" = anti-spoof mati.
PRESETS = {
    "Sangat Ringan": ("det_500m.onnx", "w600k_mbf.onnx", ""),
    "Ringan": ("det_500m.onnx", "w600k_mbf.onnx", "minifasnetv2.onnx"),
    "Sedang": ("det_10g.onnx", "w600k_mbf.onnx", "minifasnetv2.onnx"),
    "Berat": ("det_500m.onnx", "w600k_r50.onnx", "minifasnetv2.onnx"),
    "Sangat Berat": ("det_10g.onnx", "w600k_r50.onnx", "minifasnetv2.onnx"),
}

# Riset 2026-12-24 (praktik proyek open-source + template size study):
# default 5-20 sampel/orang (default 10-15), pacing ~0.5-0.7 dtk, dedup cos>=0.98
COLLECT_PACING = 0.6   # dtk antar sampel diterima
MIN_SAMPLES = 10       # jumlah sampel unik minimum per orang
DEDUP_COSINE = 0.98   # cosine embedding >= threshold -> duplikat


def collect_done(pose_done: set, samples: int) -> bool:
    """Berhenti: semua pose terisi AND jumlah sampel unik >= MIN_SAMPLES."""
    return len(pose_done) >= len(POSE_ORDER) and samples >= MIN_SAMPLES


def is_duplicate(name: str, embedding: np.ndarray, rows=None) -> bool:
    """True jika ada embedding tersimpan untuk name dengan cosine >= DEDUP_COSINE."""
    if rows is None:
        rows = storage.load_embeddings()
    v = np.asarray(embedding, dtype=np.float32).ravel()
    nv = float(np.linalg.norm(v))
    if nv <= 0:
        return False
    for r in rows:
        if not isinstance(r, dict) or r.get("name") != name or not isinstance(r.get("embedding"), list):
            continue
        w = np.asarray(r["embedding"], dtype=np.float32).ravel()
        if w.shape != v.shape:
            continue
        nw = float(np.linalg.norm(w))
        if nw <= 0:
            continue
        if float(np.dot(v, w) / (nv * nw)) >= DEDUP_COSINE:
            return True
    return False


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Absensi Pengenalan Wajah")
        self.engine: FaceEngine | None = None
        self.cap = None
        self.running = False
        self.last_frame = None
        self._tk_imgs = []
        self._last_log = {}
        self._collect_active = False
        self._samples = 0
        self._collect_tries = 0
        self._last_sample_at = 0.0
        self._pose_done: set[str] = set()
        self.threshold = tk.DoubleVar(value=0.50)
        self._build()
        self._load_engine(quiet=True)  # preset awal langsung aktif — dulu engine kosong sampai user klik manual (wajah "tidak terdeteksi" di Absen)
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.after(100, self._tick)

    # ---------- UI ----------
    def _build(self):
        top = ttk.Frame(self, padding=8); top.pack(fill="x")
        roles = models_by_role(_onnx_files())
        ttk.Label(top, text="Preset:").grid(row=0, column=0, sticky="e")
        self.preset = ttk.Combobox(top, values=list(PRESETS), width=32)
        self.preset.set("Ringan")
        self.preset.grid(row=0, column=1, padx=4)
        self.preset.bind("<<ComboboxSelected>>", lambda _e: self._apply_preset(self.preset.get()))
        ttk.Label(top, text="Detektor:").grid(row=1, column=0, sticky="e")
        self.det_model = ttk.Combobox(top, values=roles["det"], width=32)
        self.det_model.set(_pick(roles["det"], ("det_500m", "det")))
        self.det_model.grid(row=1, column=1, padx=4)
        ttk.Label(top, text="Embedder:").grid(row=1, column=2, sticky="e")
        self.emb_model = ttk.Combobox(top, values=roles["emb"], width=32)
        self.emb_model.set(_pick(roles["emb"], ("w600k_mbf", "w600k")))
        self.emb_model.grid(row=1, column=3, padx=4)
        ttk.Label(top, text="Anti-spoof:").grid(row=2, column=0, sticky="e")
        self.live_model = ttk.Combobox(top, values=[""] + roles["live"], width=32)
        self.live_model.set(_pick(roles["live"], ("minifas",)))
        self.live_model.grid(row=2, column=1, padx=4)
        ttk.Button(top, text="Muat Model", command=self._load_engine).grid(row=2, column=2, padx=4)
        ttk.Button(top, text="Refresh Daftar", command=self._refresh_models).grid(row=2, column=4, padx=4)
        for cb in (self.det_model, self.emb_model, self.live_model):
            cb.bind("<<ComboboxSelected>>", lambda _e: self._load_engine())  # ganti pilihan = langsung tes
        self.engine_status = tk.StringVar(value="Model belum dimuat")
        ttk.Label(top, textvariable=self.engine_status).grid(row=2, column=3, sticky="w")

        self.nb = ttk.Notebook(self); self.nb.pack(fill="both", expand=True, padx=8, pady=8)
        self.tab_reg = ttk.Frame(self.nb); self.tab_abs = ttk.Frame(self.nb); self.tab_data = ttk.Frame(self.nb)
        self.nb.add(self.tab_reg, text="Simpan Wajah")
        self.nb.add(self.tab_abs, text="Absen")
        self.nb.add(self.tab_data, text="Data Wajah")
        self.nb.bind("<<NotebookTabChanged>>", lambda _e: self._refresh_face_data())
        self._build_reg(); self._build_abs(); self._build_data()
        self._refresh_log(); self._refresh_face_data()

    def _preview_label(self, parent):
        lbl = ttk.Label(parent, text="Kamera belum jalan", anchor="center")
        lbl.pack(padx=8, pady=8)
        return lbl

    def _build_reg(self):
        self.reg_name = tk.StringVar()
        row = ttk.Frame(self.tab_reg, padding=8); row.pack(fill="x")
        ttk.Label(row, text="Nama Lengkap:").pack(side="left")
        ttk.Entry(row, textvariable=self.reg_name, width=30).pack(side="left", padx=6)
        ttk.Button(row, text="Buka Kamera", command=self._toggle_camera).pack(side="left", padx=4)
        ttk.Button(row, text="Mulai Pindai Wajah", command=self._start_collect).pack(side="left", padx=4)
        self.reg_label = self._preview_label(self.tab_reg)
        self.reg_progress = ttk.Progressbar(self.tab_reg, maximum=100)
        self.reg_progress.pack(fill="x", padx=8, pady=2)
        self.reg_status = tk.StringVar(value="Masukkan nama, buka kamera, ambil foto.")
        ttk.Label(self.tab_reg, textvariable=self.reg_status).pack(pady=4)

    def _build_abs(self):
        row = ttk.Frame(self.tab_abs, padding=8); row.pack(fill="x")
        ttk.Button(row, text="Buka Kamera", command=self._toggle_camera).pack(side="left", padx=4)
        ttk.Label(row, text="Threshold:").pack(side="left", padx=(12, 2))
        self.thr_label = tk.StringVar(value="0.50")
        ttk.Scale(row, from_=0.0, to=1.0, variable=self.threshold, length=160,
                  command=lambda v: self.thr_label.set(f"{float(v):.2f}")).pack(side="left")
        ttk.Label(row, textvariable=self.thr_label).pack(side="left", padx=4)
        self.abs_label = self._preview_label(self.tab_abs)
        self.abs_status = tk.StringVar(value="Buka kamera untuk mulai absen.")
        ttk.Label(self.tab_abs, textvariable=self.abs_status, font=("", 12, "bold")).pack(pady=4)
        ttk.Label(self.tab_abs, text="Riwayat absen:").pack(anchor="w", padx=8)
        self.log_box = tk.Listbox(self.tab_abs, height=8); self.log_box.pack(fill="both", expand=True, padx=8, pady=4)

    def _build_data(self):
        row = ttk.Frame(self.tab_data, padding=8); row.pack(fill="x")
        ttk.Button(row, text="Refresh", command=self._refresh_face_data).pack(side="left", padx=4)
        ttk.Button(row, text="Hapus Orang Terpilih", command=self._delete_person).pack(side="left", padx=4)
        cols = ("name", "samples", "dim", "last")
        self.data_tree = ttk.Treeview(self.tab_data, columns=cols, show="headings")
        for c, t in zip(cols, ("Nama", "Sampel", "Dimensi Embedding", "Terakhir Disimpan")):
            self.data_tree.heading(c, text=t)
        self.data_tree.pack(fill="both", expand=True, padx=8, pady=4)
        self.data_tree.bind("<<TreeviewSelect>>", lambda _e: self._show_person_detail())
        self.data_detail = tk.StringVar(
            value="Data per orang dari data/embeddings.json (angka embedding, bukan foto). Pilih baris untuk detail.")
        ttk.Label(self.tab_data, textvariable=self.data_detail).pack(pady=4)

    def _refresh_face_data(self):
        if not hasattr(self, "data_tree"):
            return
        for item in self.data_tree.get_children():
            self.data_tree.delete(item)
        for p in storage.list_people():
            self.data_tree.insert("", "end", iid=p["name"],
                                  values=(p["name"], p["samples"], p["dim"] or "-", p["last_saved"] or "-"))

    def _selected_person(self):
        sel = self.data_tree.selection()
        return sel[0] if sel else None

    def _show_person_detail(self):
        name = self._selected_person()
        if not name:
            return
        rows = [r for r in storage.load_embeddings() if isinstance(r, dict) and r.get("name") == name]
        dims = len(rows[0].get("embedding") or []) if rows else "-"
        self.data_detail.set(
            f"{name}: {len(rows)} sampel embedding (dimensi {dims}), "
            f"terakhir {rows[-1].get('saved_at','-') if rows else '-'}. "
            "Ganti embedder/preset mengharuskan daftar ulang orang ini.")

    def _delete_person(self):
        name = self._selected_person()
        if not name:
            return self._err("Pilih orang dulu di daftar.")
        if tk.messagebox.askyesno("Hapus data wajah", f"Hapus semua sampel '{name}'?", parent=self):
            storage.delete_person(name)
            self._refresh_face_data()
            self.data_detail.set(f"Data '{name}' terhapus.")

    # ---------- engine / kamera ----------
    def _refresh_models(self):
        roles = models_by_role(_onnx_files())
        for cb, vals, keys in ((self.det_model, roles["det"], ("det_500m", "det")),
                               (self.emb_model, roles["emb"], ("w600k_mbf", "w600k")),
                               (self.live_model, [""] + roles["live"], ("minifas",))):
            cur = cb.get()
            cb.configure(values=vals)
            cb.set(cur if cur in vals else _pick(vals, keys))

    def _apply_preset(self, name):
        vals = PRESETS.get(name)
        if not vals:
            return
        det, emb, live = vals
        roles = models_by_role(_onnx_files())
        if det in roles["det"]:
            self.det_model.set(det)
        if emb in roles["emb"]:
            self.emb_model.set(emb)
        self.live_model.set(live if live in roles["live"] else "")
        self._load_engine()

    def _load_engine(self, quiet=False):
        det, emb, live = self.det_model.get(), self.emb_model.get(), self.live_model.get()
        if not det or not emb:
            if not quiet:
                self._err("Pilih file .onnx detektor + embedder di folder models/.")
            return
        try:
            self.engine = FaceEngine(str(MODELS_DIR / det), str(MODELS_DIR / emb),
                                     str(MODELS_DIR / live) if live else None)
            self.engine_status.set(f"OK: {det} + {emb}" + (f" + {live}" if live else ""))
        except Exception as e:  # file hilang/model beda format -> pesan jelas, tanpa crash
            self.engine = None
            self.engine_status.set(f"Gagal memuat model: {e}")
            if not quiet:
                self._err(f"Gagal memuat model:\n{e}")

    def _toggle_camera(self):
        if self.running:
            self.running = False
            if self.cap:
                self.cap.release(); self.cap = None
            return
        self.cap = cv2.VideoCapture(0)
        if not self.cap or not self.cap.isOpened():
            self.cap = None
            return self._err("Kamera tidak ditemukan / tidak bisa dibuka.")
        self.running = True

    def _tick(self):
        try:  # finally di bawah menjamin loop kamera tidak mati oleh satu exception
            if self.running and self.cap is not None:
                ok, frame = self.cap.read()
                if ok:
                    frame = cv2.flip(frame, 1)  # mirror: tampilan, deteksi, pose, embedding konsisten mirrored
                    self.last_frame = frame
                    self._show(frame)
                    self._collect_step()
        finally:
            if self.winfo_exists():
                self.after(33, self._tick)

    def _on_abs_tab(self):
        return self.nb.select() == str(self.tab_abs)

    def _show(self, frame):
        out = frame.copy()
        if self.engine is not None:
            try:
                det = self.engine.detect_best(frame)
            except Exception:
                det = None
            if det is not None:
                x1, y1, x2, y2 = (int(v) for v in det["bbox"][:4])
                cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
                if self._on_abs_tab():
                    self._process_attendance(frame, det, out)
            elif self._on_abs_tab():
                self.abs_status.set("Tidak ada wajah terdeteksi — hadapkan wajah lurus ke kamera, dekatkan (30-80 cm).")
        elif self._on_abs_tab():
            self.abs_status.set("Model belum dimuat — pilih Preset di atas.")
        self._draw(out, self.abs_label if self._on_abs_tab() else self.reg_label)

    def _draw(self, frame_bgr, label):
        img = cv2.resize(frame_bgr, PREVIEW)
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        tk_img = ImageTk.PhotoImage(pil)
        self._tk_imgs = [tk_img]  # simpan referensi anti-GC
        label.configure(image=tk_img, text="")

    # ---------- registrasi ala Face ID: pindai struktur wajah dari segala sisi ----------
    def _start_collect(self):
        if self.engine is None:
            return self._err("Muat model dulu (tombol 'Muat Model').")
        if not self.reg_name.get().strip():
            return self._err("Nama lengkap wajib diisi.")
        if not self.running or self.last_frame is None:
            return self._err("Buka kamera dulu, hadapkan wajah, lalu mulai pindai.")
        name = self.reg_name.get().strip()
        self._pose_done, self._collect_tries = set(), 0
        # sampel unik yang sudah tersimpan untuk orang ini (re-enroll menghitung)
        self._samples = sum(1 for r in storage.load_embeddings()
                            if isinstance(r, dict) and r.get("name") == name)
        self._last_sample_at = 0.0
        self._collect_active = True
        self.reg_progress.configure(value=0)
        self.reg_status.set(f"0% — {POSE_INSTRUCTIONS['lurus']}.")

    def _missing_poses(self):
        return [p for p in POSE_ORDER if p not in self._pose_done]

    def _collect_step(self):
        """Dipanggil dari _tick. Sampel hanya diterima untuk frame yang lolos
        gerbang kualitas (skor deteksi, ukuran wajah, ketajaman) dan bukan duplikat
        (cosine embedding dengan sampel sudah disimpan >= DEDUP_COSINE -> di-skip).
        Berhenti di 100% saat kelima pose terisi dan jumlah sampel unik >= MIN_SAMPLES."""
        if not self._collect_active or self.last_frame is None or self.engine is None:
            return
        if collect_done(self._pose_done, self._samples):
            self._collect_active = False
            return
        now = time.time()
        if now - self._last_sample_at < COLLECT_PACING:
            return
        self._last_sample_at, self._collect_tries = now, self._collect_tries + 1
        pct = len(self._pose_done) / len(POSE_ORDER) * 100
        if self._collect_tries > 300:  # ~3 dtk percobaan: berhenti, jangan gantung selamanya
            self._collect_active = False
            self.reg_status.set(
                f"Berhenti di {pct:.0f}% — waktu habis. Sampel pose yang sudah masuk ({pct:.0f}%) "
                "tetap tersimpan; ulangi pindai untuk melengkapi.")
            return
        det = self.engine.detect_best(self.last_frame)
        if det is None:
            self.reg_status.set(f"{pct:.0f}% — wajah tidak terdeteksi, hadapkan ke kamera.")
            return
        x1, _y1, x2, _y2 = det["bbox"][:4]
        aligned = align(self.last_frame, det["landmarks"])
        sharp = cv2.Laplacian(cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        if det["score"] < 0.6 or (x2 - x1) < 90 or sharp < 25:
            self.reg_status.set(f"{pct:.0f}% — gambar kurang tajam/terlalu jauh, dekatkan wajah & tambah cahaya.")
            return
        pose = classify_pose(det["landmarks"])
        name = self.reg_name.get().strip()
        emb = self.engine.embedder.embed(aligned)
        if is_duplicate(name, emb):
            self.reg_status.set(f"{pct:.0f}% — duplikat (cosine >= {DEDUP_COSINE}), dilewati.")
            return
        storage.save_embedding(name, emb)
        self._samples += 1
        self._pose_done.add(pose)
        self._refresh_face_data()
        pct = len(self._pose_done) / len(POSE_ORDER) * 100
        self.reg_progress.configure(value=pct)
        if collect_done(self._pose_done, self._samples):
            self._collect_active = False
            self.reg_status.set(
                f"100% — {name}: {len(self._pose_done)}/{len(POSE_ORDER)} pose, "
                f"{self._samples}/{MIN_SAMPLES} sampel unik tersimpan.")
        elif len(self._pose_done) >= len(POSE_ORDER):
            self.reg_status.set(
                f"{pct:.0f}% — {pose} tersimpan ({self._samples}/{MIN_SAMPLES} sampel unik; "
                f"butuh {MIN_SAMPLES - self._samples} lagi).")
        else:
            nxt = self._missing_poses()[0]
            self.reg_status.set(f"{pct:.0f}% — {pose} tersimpan. Berikutnya: {POSE_INSTRUCTIONS[nxt]}.")

    # ---------- absen ----------
    def _process_attendance(self, frame, det, canvas):
        rows = storage.load_embeddings()
        if self.engine.liveness is not None:
            live = self.engine.liveness.predict(frame, det["bbox"])
            if not live["is_live"]:
                self.abs_status.set(
                    f"ANTI-SPOOF: TIDAK COCOK (skor spoof {live['spoof_score']:.0%})")
                return
        try:
            emb = self.engine.embed_face(frame, det)
        except Exception as e:
            self.abs_status.set(f"Error embedding: {e}")
            return
        name, score = storage.match(emb, rows, self.threshold.get())
        pct = f"{score * 100:.1f}%"
        if name:
            self.abs_status.set(f"{name} — {pct} — SESUAI / HADIR")
            cv2.putText(canvas, f"{name} {pct}", (int(det['bbox'][0]), max(20, int(det['bbox'][1]) - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            now = time.time()
            if now - self._last_log.get(name, 0) >= 5:  # anti-spam log per frame
                self._last_log[name] = now
                storage.append_log(name, score)
                self._refresh_log()
        else:
            self.abs_status.set(f"Tidak Dikenal — {pct} — TIDAK COCOK")

    def _refresh_log(self):
        self.log_box.delete(0, "end")
        for e in storage.load_log()[-50:]:
            if not isinstance(e, dict):
                continue
            self.log_box.insert("end", f"{e.get('time','?')}  {e.get('name','?')}  {float(e.get('score',0)) * 100:.1f}%")

    # ---------- util ----------
    def _err(self, msg):
        self.reg_status.set(msg.splitlines()[0])
        messagebox.showerror("Error", msg, parent=self)

    def _close(self):
        if self.cap:
            self.cap.release()
        self.destroy()


def main():
    App().mainloop()


if __name__ == "__main__":
    main()
