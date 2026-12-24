# Face Attendance GUI

Sistem absensi pengenalan wajah: InsightFace SCRFD + ArcFace/MobileFaceNet + MiniFASNet (opsional).

## Setup

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```

Taruh model di `models/`:

- Detektor: `det_500m.onnx` (2,4 MB, ringan) / `det_10g.onnx` (16 MB, lebih akurat) — SCRFD
- Embedder: `w600k_mbf.onnx` (13 MB, MobileFaceNet) / `w600k_r50.onnx` (166 MB, ArcFace ResNet50)
- Anti-spoofing (opsional): `minifasnetv2.onnx`

Sumber: paket model InsightFace (`buffalo_l` / `w600k_mbf`).

## Jalankan

```powershell
.\.venv\Scripts\python.exe -m src.app_gui
```

atau double-click `run_gui.bat`. Di GUI: pilih file `.onnx` → **Muat Model** → tab **Registrasi** / **Absen**.

## Data

- `data/embeddings.json` — nama + embedding 512D L2-normalized (tanpa foto mentah)
- `data/attendance_log.json` — riwayat absen

## Benchmark CLI

```powershell
.\.venv\Scripts\python.exe -m src.runner --config config.yaml
```
