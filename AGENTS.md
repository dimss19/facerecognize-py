# Aturan proyek facedetection

1. Baca `memory.json` SEBELUM menyentuh kode — itu ringkasan codebase (pengganti PRD). Baca file kode hanya yang relevan dengan tugas.
2. **Setiap perubahan WAJIB memperbarui `memory.json` pada sesi yang sama** sebelum menjawab selesai: file berubah, model, keputusan desain, bug+fix, hasil test, pekerjaan tersisa. Jangan biarkan memori basi.
3. Validasi setelah menulis: `.venv\Scripts\python.exe -m json.tool memory.json`
4. Pakai ulang `src/aligner.py` + adapter SCRFD/ArcFace/MiniFASNet yang ada; jangan tulis ulang.
5. Guardrail akurasi (alignment 5-titik, preprocessing per-adapter, L2-normalize) tidak boleh dilanggar — detail di `memory.json`.
