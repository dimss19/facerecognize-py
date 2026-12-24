# Praktik Proyek Open-Source: Enrollment Wajah dari Webcam

## Pertanyaan 1: Berapa jumlah sampel per orang yang lazim di proyek yang benar-benar jalan?

### Takeaway
Untuk proyek embedding modern (dlib/face_recognition, InsightFace/ArcFace, SFace): 5–20 sampel per orang adalah rentang umum, dengan 10 sebagai angka default yang paling sering muncul. Rentang 50–200 sampel hanya lazim di proyek klasik berbasis LBPH/Eigenfaces/Fisherfaces yang melatih classifier dari piksel mentah, bukan dari embedding terlatih.

### Cited Findings
- Proyek absensi berbasis embedding dlib (`face_recognition`, 128-D) memakai default **10 sampel bagus** per orang, dengan rentang valid 3–50 yang dapat dikonfigurasi — [mayurik12/face-attendance-system](https://github.com/mayurik12/face-attendance-system); nilai default dan rentang di kode: [config/settings.py](https://raw.githubusercontent.com/mayurik12/face-attendance-system/main/config/settings.py)
- CLI enrolment YuNet+SFace mengambil **15 shot** dari kamera dan merata-ratakannya menjadi satu wajah referensi — [teacher57/facerec](https://github.com/teacher57/facerec)
- Tool enrolment `face_recognition` lain memakai default **12 sampel** (dapat dinaikkan ke 20–30 untuk variasi pencahayaan) — [DeepWiki Facelocker](https://deepwiki.com/hxsnaatdev/Facelocker/2.2-face-enrollment)
- Sistem absensi Android berbasis InsightFace (RetinaFace+ArcFace) meminta **5 sampel** saat enrolment — [AhmedAwais10/Facial_Recognition_Attendance_System_for_Android](https://github.com/AhmedAwais10/Facial_Recognition_Attendance_System_for_Android)
- Sistem absensi YuNet+SFace lain memakai **8 sampel** terpandu — [shubhamtade/faceattend](https://github.com/shubhamtade/faceattend)
- Repo kelas/FRAS berbasis `face_recognition` menangkap sampai **10 gambar** per mahasiswa via webcam (spasi atau otomatis) — [AbhilashSomigari/FRAS](https://github.com/AbhilashSomigari/FRAS)
- Contoh verifikasi ArcFace/InsightFace memakai **2–3 gambar referensi** per orang untuk verifikasi 1:1 maupun galeri 1:N — [ishaans04/Face-Recognition](https://github.com/ishaans04/Face-Recognition)
- InsightFace Server membatasi default **maksimum 20 gambar per request** enrolment, dan kapasitas/maksimum FaceSample per Person dapat dikonfigurasi per Collection — [InsightFace server API](https://github.com/deepinsight/insightface/blob/master/server/docs/api.md); [InsightFace server user guide](https://github.com/deepinsight/insightface/blob/master/server/docs/user-guide.md)
- DeepFace menyatakan recognition-nya berbasis one-shot learning tetapi tetap mendukung **banyak foto per orang** dalam folder per identitas (mis. `Alice/Alice1.jpg`, `Alice2.jpg`) — [serengil/deepface README](https://github.com/serengil/deepface/blob/master/README.md)
- ageitgey (pembuat `face_recognition`) menegaskan library-nya memang memakai **satu gambar per orang** secara default, dan memakai lebih banyak gambar butuh classifier tambahan di atas embedding — [Face Recognition Accuracy Problems wiki](https://github.com/ageitgey/face_recognition/wiki/Face-Recognition-Accuracy-Problems)

### Pembanding era klasik (bukan embedding terlatih)
- 50 sampel per user untuk model KNN Haar-cascade — [BiplabaKrSamal/InstantAttend](https://github.com/BiplabaKrSamal/InstantAttend)
- 60 sampel per orang untuk FisherFace/LBPH, ditolak bila wajah bukan tepat satu — [chan-tech5/Smart-Attendance-System](https://github.com/chan-tech5/Smart-Attendance-System)
- 100 gambar dari webcam per orang sebelum training — [ironsupr/face_recognition_attendance_system](https://github.com/ironsupr/face_recognition_attendance_system)
- Sampai 200 crop grayscale per orang untuk Eigenfaces/Fisherfaces/LBPH — [kheireddinedev00/mini-attendance-system](https://github.com/kheireddinedev00/mini-attendance-system)

### Inferences
- Angka 50–200 bukan rekomendasi untuk pipeline embedding modern; angka itu kebutuhan training classifier klasik dari piksel. Membandingkan "100 sampel" dari tutorial LBPH dengan "10 sampel" dari proyek dlib tanpa konteks algoritma akan menyesatkan.
- Untuk InsightFace/dlib/SFace, titik tengah yang defensible dari bukti di atas adalah sekitar 10–15 sampel berkualitas per orang, bukan puluhan frame mentah berurutan.

### Gaps
- Tidak ditemukan benchmark resmi (poster paper/vendor) yang menyatakan N optimal universal; angka-angka di atas adalah default repo, bukan hasil eksperimen terkendali.
- Sebagian besar repo kecil tidak melaporkan alasan pemilihan N (akurasi/FAR/FRR terukur).

## Pertanyaan 2: Bagaimana pacing-nya — jeda antar-sample, dan apakah pengguna dipandu memutar kepala / multi-pose?

### Takeaway
Pola yang berulang: ambil satu sampel setiap ~0,5–0,7 detik (bukan setiap frame webcam), dan instruksikan pengguna untuk sedikit memutar/mencondongkan kepala antar-sampel. Proyek yang lebih matang memandu pose secara eksplisit per tahap (lurus → kiri → kanan → atas/bawah); proyek tutorial lama umumnya hanya mengambil frame berurutan tanpa panduan pose sama sekali.

### Cited Findings
- `facerec` mengambil 15 shot **satu setiap 0,5 detik**, menunggu bila tidak ada wajah dan jeda bila lebih dari satu wajah, dengan progress bar; Ctrl+C membatalkan tanpa menyimpan — [teacher57/facerec](https://github.com/teacher57/facerec)
- Facelocker memakai interval minimum **0,7 detik** antar-sampel; alasannya dinyatakan eksplisit: interval lebih pendek menghasilkan frame yang terlalu mirip satu sama lain — [DeepWiki Facelocker](https://deepwiki.com/hxsnaatdev/Facelocker/2.2-face-enrollment)
- `faceattend` UI menangkap frame **sekitar setiap 700 ms** sampai terkumpul 8 sampel bagus — [shubhamtade/faceattend](https://github.com/shubhamtade/faceattend)
- Proyek absensi dlib meminta pengguna "sedikit memutar kepala antar-sampel" sambil menjaga tepat satu wajah dalam frame — [mayurik12/face-attendance-system](https://github.com/mayurik12/face-attendance-system)
- Proyek absensi lain memakai **20 sampel terpandu dengan petunjuk pose** (kiri, kanan, miring, dst.) — [Joel-5822/attendance-management-face-recognition](https://github.com/Joel-5822/attendance-management-face-recognition)
- Sistem multi-kamera menggambar ring ala Face ID yang terisi saat pengguna memutar kepala (tengah → kiri → kanan) selama enrollment terpandu — [M-M-Akash/Face_Recognition_System](https://github.com/M-M-Akash/Face_Recognition_System)
- InsightFace PersonAnalysis secara eksplisit menyarankan meregistrasi beberapa foto **untuk menutup sudut pandang berbeda**, contohnya foto depan + foto samping (`alice_front.jpg`, `alice_side.jpg`) — [InsightFace person_analysis.md](https://github.com/deepinsight/insightface/blob/master/python-package/docs/person_analysis.md)
- Tutorial klasik umumnya menangkap frame demi frame sampai jumlah target tercapai tanpa jeda eksplisit dan tanpa panduan pose (loop baca frame → deteksi → simpan → naikkan counter, berhenti pada N) — [ironsupr/face_recognition_attendance_system](https://github.com/ironsupr/face_recognition_attendance_system) (deskripsi alur capture 100 gambar)

### Inferences
- Jeda ~0,5–0,7 dtk tampaknya dipilih agar ada mikro-gerakan alami antar-frame, sehingga sampel tidak nyaris identik. Tidak ada bukti bahwa jeda ini dari literatur; ini konvensi praktis repo.
- Panduan pose eksplisit (lurus/kiri/kanan/atas/bawah) adalah pola minoritas yang baru di repo-repo belakangan; mayoritas repo lama/dasar tidak memandunya dan hanya mengandalkan variasi alami selama beberapa detik perekaman.

### Gaps
- Tidak ditemukan sumber primer yang memvalidasi interval 0,5 dtk vs 0,7 dtk vs 1 dtk secara eksperimental.
- Tidak ditemukan panduan pacing resmi dari InsightFace/DeepFace untuk rantai webcam langsung (docs mereka berorientasi foto/video file, bukan sesi enrollment interaktif).

## Pertanyaan 3: Apakah sampel dideduplikasi / dipilih berdasarkan kualitas atau kemiripan embedding?

### Takeaway
Proyek modern yang serius menyaring sampel saat capture (ukuran wajah, blur, pose, deteksi tepat satu wajah) dan menolak duplikat berdasarkan kemiripan embedding. Implementasi paling konkret yang ditemukan: tolak sampel yang kemiripan cosine-nya ≥ 0,98 terhadap sampel orang yang sama (InsightFace), buang outlier yang jauh dari rata-rata orangnya, dan tolak frame blur/kecil. Tutorial klasik sebagian besar tidak melakukan dedup sama sekali.

### Cited Findings
- InsightFace PersonAnalysis menetapkan `duplicate_similarity_threshold` default **0,98**: sampel wajah pada/di atas ambang itu dianggap duplikat dan ditolak; penolakan juga terjadi bila tidak terbaca, tidak ada wajah, banyak wajah, atau gagal cek kualitas — [InsightFace person_analysis.md](https://github.com/deepinsight/insightface/blob/master/python-package/docs/person_analysis.md)
- InsightFace PersonAnalysis juga mensyaratkan minimum ukuran sisi wajah untuk registrasi (**32 px** default) dan wajah harus punya 5 landmark valid; sampel yang valid dan berbeda dipertahankan tanpa batas jumlah per orang — [InsightFace person_analysis.md](https://github.com/deepinsight/insightface/blob/master/python-package/docs/person_analysis.md)
- InsightFace Server mode `standard` mensyaratkan tepat satu wajah usable plus cek ukuran, skor deteksi, ketajaman, kecerahan, dan pose; mode `strict` menambah syarat: kemiripan terbaik sampel terhadap orangnya sendiri harus melebihi kemiripan terbaiknya terhadap orang lain — [InsightFace server user guide](https://github.com/deepinsight/insightface/blob/master/server/docs/user-guide.md); [InsightFace server API](https://github.com/deepinsight/insightface/blob/master/server/docs/api.md)
- `faceattend` menerapkan quality gate (ukuran wajah, cahaya, blur, pose) + liveness + **outlier rejection** (sampel jauh dari rata-rata orangnya dibuang) + duplicate detection terhadap orang yang sudah terdaftar — [shubhamtade/faceattend](https://github.com/shubhamtade/faceattend)
- Proyek absensi dlib menolak frame bila tidak ada wajah, lebih dari satu wajah, wajah terlalu kecil (min. 80 px), atau blur (Laplacian variance < 40); hanya sampel "bagus" yang dihitung ke target — [mayurik12/face-attendance-system](https://github.com/mayurik12/face-attendance-system); [config/settings.py](https://raw.githubusercontent.com/mayurik12/face-attendance-system/main/config/settings.py)
- Sistem multi-kamera mencantumkan quality gate enrollment: confidence deteksi, ukuran wajah, blur, dan **penolakan near-duplicate** — [M-M-Akash/Face_Recognition_System](https://github.com/M-M-Akash/Face_Recognition_System)
- Tutorial klasik LBPH/100-gambar tidak mendeskripsikan dedup maupun seleksi kualitas selain deteksi satu wajah — [ironsupr/face_recognition_attendance_system](https://github.com/ironsupr/face_recognition_attendance_system); [kheireddinedev00/mini-attendance-system](https://github.com/kheireddinedev00/mini-attendance-system)

### Inferences
- Dedup embedding (cosine ≥ ~0,98) dan penyaringan kualitas adalah praktik vendor/proyek matang, bukan praktik tutorial. Tanpa dedup, capture berurutan tiap frame mudah menghasilkan 10 sampel yang isinya nyaris sama.
- Ambang 0,98 adalah default satu vendor (InsightFace); tidak ada bukti itu universal — nilainya terkait model dan distribusi skornya.

### Gaps
- Tidak ditemukan studi yang mengukur keuntungan dedup 0,98 vs tanpa dedup pada enrollment webcam.
- Nilai ambang blur/ukuran wajah bervariasi per repo dan tidak dikalibrasi terhadap kamera tertentu di sumber-sumber ini.

## Pertanyaan 4: Single template (satu embedding rata-rata) vs multiple gallery embeddings — mana yang lebih umum, dan kenapa?

### Takeaway
Keduanya hidup berdampingan dan pilihannya mengikuti arsitektur pencocokan, bukan preferensi abstrak: (a) proyek capture-webcam kecil umumnya merata-ratakan semua sampel menjadi **satu template** per orang (paling sederhana, hemat storage/transmisi); (b) framework galeri/server (InsightFace Server, DeepFace `find`) menyimpan **banyak embedding per orang** dan mencocokkan dengan skor sampel terbaik (max) — ini yang dominan di level framework. Dukungan literatur: averaging disebut sebagai pendekatan standar ArcFace untuk menggabungkan embedding. Keduanya sah; multiple-template lebih toleran variasi pose/cahaya, single-averaged lebih ringkas dan menekan noise.

### Cited Findings
- `facerec` (SFace): 15 shot **dirata-ratakan menjadi satu wajah** referensi; mode file juga merata-ratakan semua foto satu-wajah dalam folder — [teacher57/facerec](https://github.com/teacher57/facerec)
- Facelocker: banyak sampel dihitung embedding-nya lalu **dirata-ratakan menjadi satu reference embedding** yang disimpan sebagai JSON — [DeepWiki Facelocker](https://deepwiki.com/hxsnaatdev/Facelocker/2.2-face-enrollment)
- Proyek absensi multi-pose: semua sampel (20 dari webcam terpandu atau 15–25 foto) **dirata-ratakan menjadi satu deskriptor 128-D L2-normalized** — [Joel-5822/attendance-management-face-recognition](https://github.com/Joel-5822/attendance-management-face-recognition)
- Contoh ArcFace/InsightFace: `aggregator.py` me-mean beberapa reference embedding menjadi satu untuk verifikasi, tetapi galeri 1:N-nya tetap menyimpan embedding multi-identitas — [ishaans04/Face-Recognition](https://github.com/ishaans04/Face-Recognition)
- Literatur: menggabungkan embedding wajah lazim dilakukan dengan **averaging** (dirujuk sebagai pendekatan ArcFace) di samping voting; template = rata-rata embedding banyak gambar orang yang sama — [Hofer 2021, Combining Embeddings](https://digidow.eu/publications/2021-hofer-tr-combiningembeddings/Hofer_2021_CombiningEmbeddings.pdf)
- InsightFace Server sebaliknya menyimpan **setiap FaceSample sebagai embedding tersendiri**; saat search, tiap Person mendapat **skor tertinggi dari sampel-sampelnya** (max-matching), lalu hasil di atas threshold diurutkan — [InsightFace server API](https://github.com/deepinsight/insightface/blob/master/server/docs/api.md)
- InsightFace PersonAnalysis menyimpan semua sampel wajah valid yang berbeda dalam matriks referensi (tanpa batas per orang; khusus body-reference dibatasi default 4 per orang) — [InsightFace person_analysis.md](https://github.com/deepinsight/insightface/blob/master/python-package/docs/person_analysis.md)
- DeepFace `find` membandingkan gambar query terhadap **setiap gambar** dalam pohon folder per identitas — struktur database-nya memang folder-per-orang berisi banyak foto — [serengil/deepface README](https://github.com/serengil/deepface/blob/master/README.md)
- Proyek absensi dlib menyimpan **setiap sampel sebagai baris embedding terpisah** (`face_embeddings` per sampel) dan saat pencocokan mengambil jarak terdekat (nearest/sample-minimum) ke semua sampel tersimpan — [mayurik12/face-attendance-system](https://github.com/mayurik12/face-attendance-system)
- ageitgey memberi tiga opsi resmi untuk multi-gambar: (1) `compare_faces` per folder dan cocok bila salah satu True (ekuivalen max-matching), (2) latih classifier (mis. SVC/KNN) di atas semua embedding, (3) clustering + verifikasi terhadap anggota cluster terdekat — [ageitgey/face_recognition issue #217](https://github.com/ageitgey/face_recognition/issues/217); wiki-nya menunjuk contoh KNN multi-gambar — [Face Recognition Accuracy Problems wiki](https://github.com/ageitgey/face_recognition/wiki/Face-Recognition-Accuracy-Problems)
- Bukti anekdotal komunitas: rata-rata 3 embedding dlib menurunkan jarak ke foto ke-4 orang yang sama (0,388 → 0,319) dibanding satu embedding — [ageitgey/face_recognition issue #501](https://github.com/ageitgey/face_recognition/issues/501)

### Inferences
- Pembelahan utamanya bukan "benar vs salah" melainkan skala: single-averaged-template dipilih proyek kecil/lokal karena storage dan logika pencocokan paling sederhana (satu vektor per orang); multiple-template + max dipilih framework galeri karena variasi pose/pencahayaan antar-sampel bisa membuat rata-rata menjadi "wajah hantu" yang tidak mirip sampel mana pun secara khusus.
- Averaging bekerja baik bila sampel-sampelnya homogen (pose frontal serupa dalam satu sesi webcam); max-matching lebih aman bila sampel mencakup pose/cahaya yang beragam — konsisten dengan alasan InsightFace menyarankan foto depan+samping disimpan sebagai sampel terpisah, bukan dilebur.
- Kedua pendekatan berbagi syarat yang sama: embedding harus L2-normalized/se-ruang model, dan pencocokan membandingkan terhadap semua template yang tersimpan.

### Gaps
- Tidak ditemukan perbandingan terkendali single-averaged vs multiple-max pada data enrollment webcam dengan metrik FAR/FRR; klaim keunggulan salah satunya dalam sumber di atas bersifat desain/konvensi, bukan eksperimen.
- PDF Hofer hanya dapat diakses sebagai snippet pencarian; detail angka perbandingannya tidak terverifikasi dari teks penuh.
