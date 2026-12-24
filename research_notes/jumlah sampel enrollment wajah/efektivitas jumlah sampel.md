# Efektivitas Jumlah Sampel per Identitas (Face Recognition)

## Pertanyaan: Apakah 5 sampel (1 per pose) sudah cukup, atau butuh lebih banyak (10-15)?

### Takeaway
- Titik operasional minimum ~3-5 sampel unik per identitas (Template Adaptation: saturasi ~3 media; Faltemier: 4-5 signifikan vs 1).
- Angka yang banyak dipakai proyek dan dataset: default 10-15 sampel/orang; IJB-A rata-rata 11.4 gambar/subjek.
- Sampel harus tersebar di pose (heterogeneous); menambah di pose yang sama tanpa kontribusi baru (dedup) tidak meningkatkan akurasi.
- Dedup: cosine >= 0,98 (InsightFace) / 0,985 (arXiv 2611.11391) m batas duplikat.

### Cited Findings
- Template Adaptation for Face Verification and Identification (arXiv:1603.03958): "performance saturates at about 3 media per template"; 1 media vs 64: 19% decrease in verification scores; largest benefit for few media.
- Faltemier, Bowyer, Flynn 2008 (Multi-Instance Enrollment, ND-2006, 888 subjects, 13,450 scans): multiple images in gallery improve performance vs single image; 4-5 images signifikan; heterogeneous (varied expressions) outperforms homogeneous; optimal mixed gallery N+N+H+H+H (91.5% TAR@FAR=0.1%).
- "Let the Gallery Learn Itself" (arXiv:2611.11391): dedup threshold theta=0.985; saturate within 5-10 matches; single frontal vs 4 archived: TAR@FAR=0.001 82.3% -> 91.7%; at 45° yaw +23 points (71.2% -> 94.5% Rank-1); gallery covers operating yaw range at ~5-10 matches.
- IJB-A (IJB-A dataset): average 11.4 images and 4.2 videos per subject (5712 images, 2085 videos, 500 subjects).
- NIST FRVT (IR.8009): enrolling all historical images (K_i > 1) substantially reduces miss rates vs recent/single.
- InsightFace dedup: cosine >= 0,98 untuk menolak duplikat (dari catatan riset proyek open-source).

### Synthesis / Rekomendasi untuk proyek ini
- Default MIN_SAMPLES = 10 sampel unik per orang (di dalam rentang 10-15 yang dipakai proyek), bukan 5.
- Stop pindai hanya ketika kelima pose terisi AND jumlah sampel unik >= 10; frame duplikat (cosine >= 0.98 dengan embedding tersimpan) di-skip.
- Pacing antar sampel: ~0.5-0.7 dtk (kode: COLLECT_PACING=0,6 dtk).

### Gaps
- Sumber yang ditemukan adalah studi/persetujuan akademis dan repo praktik; belum ada benchmark khusus SCRFD+MobileFaceNet (pipeline proyek ini) yang memetakan N vs TAR/FAR untuk N=1,3,5,10.
- Efek jumlah sampul pada arah yaw/pitch spesifik untuk pipeline ini belum terukur di kamera.
