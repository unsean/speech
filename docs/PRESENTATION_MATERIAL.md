# Materi Presentasi Lengkap — Real-time Bilingual Meeting Transcription

Dokumen ini adalah SUMBER UTAMA materi presentasi. Per slide ada tiga bagian:

- **Isi slide** — apa yang tampil di layar (untuk audience)
- **Script** — apa yang diucapkan (bahasa lisan natural, bukan dibaca kata per kata — hafalkan alurnya)
- **Di baliknya** — pemahaman dalam untuk Q&A. Ini yang membuat kalian terlihat
  mengerti sistemnya, bukan hafalan. Dosen menilai dari pertanyaan, bukan dari slide.

Target durasi: ~12-14 menit + Q&A. Pembagian 5 pembicara:

- **P1**: Slide 1-3 (intro, problem, arsitektur) — ~2.5 menit
- **P2**: Slide 4-6 (Whisper, model, inference stack) — ~2.5 menit
- **P3**: Slide 7-9 (streaming, state machine, code-switching) — ~3 menit
- **P4**: Slide 10-13 (hallucination defense, validasi, diarization, deployment) — ~3 menit
- **P5**: Slide 14-18 (live demo screenshot, evaluasi, user testing, limitasi, closing) — ~2.5 menit

---

## SLIDE 1 — Title

**Isi slide:**
- Judul: "Real-time Bilingual Meeting Transcription with Speaker Diarization"
- Subjudul: "Offline Indonesian-English code-switching transcription on consumer hardware"
- Nama + NIM kelima anggota, kelas Speech Recognition BINUS

**Script:**

"Selamat pagi Pak. Project kami: sistem transkripsi meeting real-time untuk
percakapan campuran Indonesia-Inggris, lengkap dengan label siapa bicara —
dan semuanya jalan offline di laptop consumer. Perkenalkan kami [nama-nama]."

*(15-20 detik maksimal. Jangan lama-lama di sini.)*

---

## SLIDE 2 — Problem: Code-Switched Meetings

**Isi slide:**
- Meeting online di Indonesia hampir selalu campur Indonesia-Inggris
- Tools yang ada: cloud captioning — data keluar mesin, biaya per menit, butuh internet stabil
- Lemah di bahasa Indonesia + code-switching; tidak tahu siapa bicara
- Pertanyaan riset: real-time + akurat + speaker label + offline di hardware mahasiswa?

**Script:**

"Konteksnya: kuliah dan meeting online di Indonesia itu campur dua bahasa —
kalimat Indonesia diselipi istilah Inggris seperti 'deadline', 'backend',
'deployment'. Tools transkripsi yang ada sekarang, misalnya caption bawaan
Zoom, pertama sering salah di bahasa Indonesia; kedua cloud-based — data
meeting keluar ke server pihak ketiga dan ada biaya per menit; ketiga,
mereka tidak tahu siapa yang bicara. Jadi pertanyaan project kami: bisakah
dibuat transkripsi yang real-time, akurat untuk code-switching, tahu siapa
bicara, dan jalan sepenuhnya offline di hardware mahasiswa?"

**Di baliknya:**
- Kenapa offline penting: privacy institusi (data meeting tidak keluar), tidak
  tergantung internet, tanpa biaya recurring. Ini selling point utama.
- Kenapa hardware mahasiswa: requirement project — kalau butuh server GPU,
  tidak ada bedanya dengan cloud, keuntungan offline hilang.
- "Code-switching" = fenomena linguistik nyata: penutur bilingual mencampur
  bahasa dalam satu kalimat. Ini kasus tersulit untuk ASR karena model harus
  memutuskan bahasa per-kata, bukan per-kalimat.

---

## SLIDE 3 — System Overview: Tiga Spesialis, Bukan Satu Model Raksasa

**Isi slide:**
- Diagram alur 5 kotak: Audio Capture (mic/system/per-app) → VAD (Silero) →
  Whisper large-v3-turbo (streaming wrapper, partial→final) → ECAPA-TDNN
  (voice fingerprint) → Browser UI (live transcript per speaker)
- Catatan: audio internal mono float32 16 kHz; tiap komponen dievaluasi terpisah
- GPU inference diserialisasi oleh satu worker thread khusus

**Script:**

"Arsitektur besarnya seperti ini — bukan satu model raksasa, tapi pipeline
spesialis. Audio masuk dari mic, system audio, atau per-aplikasi. Komponen
pertama, VAD — voice activity detection — memisahkan suara manusia dari
silence dan noise, sekaligus menentukan kapan satu ucapan selesai. Kedua,
Whisper mengubah audio jadi teks — di sinilah kontribusi engineering utama
kami, karena Whisper sebenarnya bukan model streaming, kami yang membuatnya
streaming. Ketiga, ECAPA-TDNN mengambil sidik jari suara tiap ucapan untuk
menentukan siapa yang bicara. Hasilnya tampil live di browser. Satu detail
penting: semua inference GPU diserialisasi lewat satu worker thread khusus,
karena konteks CUDA tidak aman dipakai bersamaan dari banyak thread."

**Di baliknya:**
- Kenapa pipeline, bukan end-to-end: tidak ada model end-to-end yang kuat
  sekaligus untuk code-switching Indonesia-Inggris + diarization + streaming.
  Pipeline membuat tiap komponen bisa dievaluasi dan diganti independen —
  misalnya kami bisa benchmark 5 ukuran Whisper tanpa menyentuh diarization.
- Kenapa 16 kHz mono float32: itu input native Whisper dan silero — satu
  format internal menghindari konversi berulang dan bug sample-rate.
- Kenapa thread serialization: PyAudioWPatch di Windows tidak thread-safe
  antar-instance (hard crash tanpa traceback!), dan CUDA context contention
  membuat inference tidak deterministik. Satu worker = satu antrian prioritas
  = perilaku reproducible. Final pass dapat prioritas lebih tinggi daripada
  draft partial — makanya latency final rendah.
- Konsep kunci arsitektur: posisi audio dipakai sebagai POSISI SAMPEL ABSOLUT
  di seluruh batas VAD/transcriber — bukan index chunk relatif — jadi tidak
  ada ambiguitas alignment saat buffer bergulir.

---

## SLIDE 4 — Inside Whisper: Encoder-Decoder Transformer

**Isi slide:**
- Alur: audio 30 detik → log-Mel spectrogram (128 bins) → conv stem →
  ENCODER 32 layer (jalan 1x per window) → DECODER autoregressive
  (jalan ratusan kali, token per token)
- Box highlight: "Decoder adalah bottleneck kecepatan, bukan encoder"

**Script:**

"Sebelum ngomongin model choice, perlu ngerti struktur Whisper dulu. Whisper
itu encoder-decoder transformer. Audio 30 detik diubah jadi log-Mel
spectrogram — anggap saja 'suara sebagai gambar'. Encoder 32 layer
bidirectional self-attention memahami audio — fonem, intonasi, konteks —
dan jalan SATU KALI per window. Decoder autoregressive — dia membangkitkan
teks token per token, dan tiap token attend ke token sebelumnya plus output
encoder lewat cross-attention. Decoder jalan SEKALI PER TOKEN — jadi bisa
100 sampai 300 kali per window. Dari sini kelihatan: bottleneck kecepatan
itu decoder, bukan encoder. Fakta ini yang menentukan pilihan model kami
di slide berikutnya."

**Di baliknya:**
- Log-Mel spectrogram: representasi time-frequency yang meniru persepsi
  pendengaran manusia (skala Mel non-linear — manusia lebih sensitif di
  frekuensi rendah). 128 mel bins untuk v3.
- Autoregressive artinya token ke-n diprediksi dari token 1..n-1 — tidak bisa
  diparalelkan dalam satu window. Inherently sequential → di situlah biaya
  latency terbesar.
- Cross-attention: decoder "melihat" representasi audio dari encoder saat
  memilih tiap token — inilah bagaimana teks dikondisikan oleh audio.
- Beam search vs greedy: greedy memilih token probabilitas tertinggi tiap
  langkah (cepat, kadang suboptimal); beam menyimpan n hipotesis terbaik
  (lebih akurat, lebih mahal). Kami pakai beam 2 untuk final pass — titik
  tengah terukur — dan beam 1 untuk draft partial yang akan ditimpa anyway.
- Repetition penalty: decoder transformer punya kecenderungan looping
  ("dan kemudian dan kemudian..."). Penalty 1.1 menurunkan probabilitas
  token yang sudah muncul — penting untuk meeting nyata yang panjang.

---

## SLIDE 5 — Why large-v3-turbo: Pruning + Benchmark Sendiri

**Isi slide:**
- OpenAI memangkas decoder 32→4 layer lalu fine-tune (BUKAN distillation);
  encoder utuh; parameter 1.550M→809M; kerja per token turun ~8x
- Tabel benchmark sendiri: tiny/base 37-44% (unusable), small 17.4%,
  medium 10.9%, large-v3-turbo 10.2% @ RTF 0.046, large-v3 terlalu berat

**Script:**

"large-v3-turbo itu bukan model yang dilatih dari nol — OpenAI memangkas
decoder large-v3 dari 32 layer jadi 4 layer, lalu fine-tune. Encoder-nya
tidak disentuh. Karena bottleneck-nya di decoder — seperti slide tadi —
peangkasan ini memotong kerja per token hampir 8 kali lipat tepat di tempat
yang paling menentukan kecepatan. Dan kami tidak percaya klaim begitu saja —
kami benchmark semua ukuran model di FLEURS Indonesian: tiny dan base 37
sampai 44 persen WER, tidak bisa dipakai; small 17.4; medium 10.9; turbo
10.2 persen DAN paling cepat — RTF 0.046 artinya 22 kali lebih cepat dari
real-time. Jadi pilihan kami data-driven, bukan ikut-ikutan."

**Di baliknya:**
- Pruning vs distillation — jangan salah sebut: distillation melatih model
  kecil meniru output model besar; pruning memotong struktur model besar
  lalu fine-tune sisa layer. Turbo = pruning + fine-tune.
- RTF (real-time factor) = waktu inference dibagi durasi audio. 0.046 =
  1 detik audio diproses dalam 46 ms. Syarat streaming: RTF jauh di bawah 1
  karena ada overhead retranskripsi.
- WER (word error rate) = (substitusi + insersi + delesi) / jumlah kata
  referensi. Semakin rendah semakin baik.
- Kenapa bukan large-v3: akurasi mirip turbo, tapi decoder 32 layer tidak
  real-time di GPU laptop 4 GB — requirement project adalah hardware
  mahasiswa.
- FLEURS = benchmark read-speech multilingual dari Google — dipakai karena
  ada transkrip referensi yang terverifikasi untuk bahasa Indonesia.

---

## SLIDE 6 — Inference Stack: faster-whisper, CTranslate2, Quantization

**Isi slide:**
- faster-whisper = implementasi ulang Whisper di atas CTranslate2
  (engine inference C++ yang dioptimasi), bukan PyTorch
- int8_float16 quantization: sebagian besar komputasi integer 8-bit →
  memori 4x lebih kecil + akselerasi tensor core
- Kenapa akurasi bertahan: error pembulatan kuantisasi hampir tidak pernah
  mengubah token pemenang softmax
- Konfigurasi beam: beam 2 untuk final pass, beam 1 (greedy) untuk partial

**Script:**

"Di bawah modelnya ada lapisan yang sering dilupakan orang — inference
engine-nya. Kami tidak pakai PyTorch bawaan OpenAI, tapi faster-whisper,
yang menjalankan weight Whisper yang sama di atas CTranslate2 — engine C++
yang dioptimasi untuk inference transformer. Ditambah quantization
int8-float16: sebagian besar komputasi dilakukan dalam integer 8-bit.
Efeknya memori turun sampai 4 kali dan dapat akselerasi tensor core di GPU.
Pertanyaan wajarnya: akurasi tidak rusak? Jawabannya: hampir tidak —
karena yang dibulatkan itu weight dan aktivasi, tapi keputusan token itu
diambil dari softmax — error pembulatan kecil hampir tidak pernah cukup
besar untuk mengubah token pemenang. Yang penting justru konfigurasi
decoding: final pass pakai beam 2 untuk kualitas, partial draft pakai
greedy karena dia akan ditimpa anyway — tidak ada gunanya mahal-mahal."

**Di baliknya:**
- CTranslate2 melakukan kernel fusion, memory reuse, dan batching internal —
  overhead Python PyTorch hilang. Di measurement kami inference final pass
  ~160-230 ms untuk ucapan 4-5 detik di RTX 4070.
- int8_float16: weight disimpan int8, aktivasi float16 di tensor core.
  Alternatif int8 penuh untuk CPU.
- Kenapa ini penting untuk defense: menunjukkan kalian ngerti bedanya MODEL
  (weights + arsitektur) vs ENGINE (cara menjalankannya). Dua keputusan
  independen yang sama-sama menentukan performa akhir.
- Terukur di lapangan: footprint total hanya 2.1 GB dari 8 GB VRAM di
  RTX 4070 — masih lega bahkan untuk GTX 1650 Ti 4 GB.

---

## SLIDE 7 — Streaming: Membuat Model Non-Streaming Jadi Streaming

**Isi slide:**
- Whisper BUKAN streaming-native — butuh window audio lengkap
- Tiga teknik: (1) growing sliding window — retranskripsi dari awal ucapan
  sampai "sekarang" tiap 1.4 detik; (2) partial→final — draft live abu-abu,
  final pass konteks lengkap saat VAD menutup ucapan; (3) local agreement —
  prefix stabil terkunci visual, hanya tail yang rewrite
- Hasil terukur: finalisasi mean 252.8 ms setelah ucapan ditutup
  (diukur di app live, bukan harness)

**Script:**

"Ini kontribusi engineering utama kami. Whisper itu didesain untuk file
audio lengkap — dia tidak streaming-native. Kami mengubahnya jadi sistem
streaming dengan tiga teknik. Pertama, growing sliding window: selama orang
masih bicara, kami retranskripsi audio dari awal ucapan sampai 'sekarang'
setiap 1.4 detik — karena kata-kata awal tetap di dalam window, mereka tidak
pernah terpotong di tengah. Kedua, alur partial-ke-final: teks draft abu-abu
muncul selama bicara, lalu saat VAD mendeteksi ucapan selesai, satu final
pass dengan konteks akustik lengkap menghasilkan teks definitif yang lebih
akurat. Ketiga, local agreement: kami bandingkan hipotesis berturut-turut dan
mengunci prefix yang sudah stabil — jadi teks di layar tidak lompat-lompat,
hanya bagian tail yang masih rewrite. Hasilnya terukur di aplikasi live —
bukan simulasi: finalisasi rata-rata 252.8 milidetik setelah ucapan selesai."

**Di baliknya:**
- Kenapa retranskripsi dari awal, bukan melanjutkan: Whisper tidak punya
  state antar window yang bisa dilanjutkan — satu-satunya cara memanfaatkan
  konteks penuh adalah memproses ulang window yang membesar. Harganya:
  komputasi redundan — makanya RTF rendah penting.
- Interval retranskripsi 1.4 detik adalah trade-off: lebih rapat = draft lebih
  halus tapi GPU kerja terus; lebih jarang = hemat tapi draft terasa lambat.
- First pass lebih cepat lagi (0.5 detik) supaya user melihat teks dalam
  ~1 detik sejak mulai bicara — psychological feedback penting.
- Final pass melihat konteks akustik lengkap → biasanya lebih akurat daripada
  partial manapun — inilah justifikasi arsitektur dua-tier.
- Angka 252.8 ms itu end-to-end di app live lewat loopback (5 ucapan, 7 final,
  range 194-350) — komponennya: sisa buffer VAD + inference ~160-230 ms +
  websocket. Latency ini diukur dengan readout yang sama yang tampil di UI.

---

## SLIDE 8 — Streaming State Machine: Detail di Baliknya

**Isi slide:**
- Alur event: chunk audio 100 ms → VAD emit start/end sample-position →
  transcriber buka/tutup segmen → progressive jobs (beam 1) selama bicara,
  satu final job (beam 2) saat tutup → worker GPU serial → event ke UI
- Force-commit: ucapan >10 detik dipotong di TITIK ENERGI TERENDAH
  (micro-pause antar kata), bukan posisi arbitrer
- Ring buffer 35 detik ber-index posisi sampel absolut

**Script:**

"Detailnya begini. Audio masuk dalam chunk 100 milidetik. VAD mengeluarkan
event start dan end dalam satuan posisi sampel absolut — bukan index chunk —
jadi alignment tidak pernah ambigu walaupun buffer terus bergulir. Setiap
ucapan jadi satu segmen: selama segmen terbuka, progressive jobs beam-1
menghasilkan draft; saat segmen tertutup, satu final job beam-2 diantrikan
dengan prioritas lebih tinggi — draft yang masih jalan langsung dibatalkan
supaya GPU langsung bebas untuk final. Ada satu kasus edge yang menarik:
kalau orang bicara nonstop lebih dari 10 detik, segmen dipaksa commit.
Versi awal memotong di posisi arbitrer — sering pas di tengah vokal —
dan Whisper yang menerima audio berawalan fonem rusak jadi menghasilkan
teks aneh bahkan halusinasi. Sekarang potongan dipilih di titik energi
terendah dalam window 1.5 detik — orang yang bicara nonstop pun tetap punya
micro-pause 100 sampai 300 milidetik antar kata."

**Di baliknya:**
- Ring buffer 35 detik: cukup untuk window maksimum 10 detik + margin segmen
  panjang. Fetch selalu dalam posisi absolut, di-clip ke rentang yang masih
  tersimpan.
- Pembatalan draft saat final masuk: draft sudah tidak berguna begitu final
  pass dijadwalkan — membebaskan GPU mengurangi latency final secara langsung.
- Threading: feed audio jalan di thread capture, handle_result di worker
  thread — semua state shared dijaga satu lock dengan critical section kecil.
- Kenapa force-commit diperlukan sama sekali: window Whisper maksimum 30
  detik, dan retranskripsi window yang membesar tanpa batas biayanya
  kuadratik — commit berkala menjaga kerja per-pass tetap kecil.
- Kasus nyata yang memperlihatkan ini: continuous speech menghasilkan kata
  terpotong di batas segmen DAN memicu halusinasi — perbaikan ini diukur
  dengan regression harness, bukan coba-coba.

---

## SLIDE 9 — Code-Switching: The Bilingual Priming Fix

**Isi slide:**
- Kegagalan yang ditemukan: decoder commit ke Indonesia → kata Inggris dieja
  fonetis: "basically"→"basikali", "database"→"data base"
- Fix: initial prompt bilingual menjaga decoder tetap orthographically bilingual
- Terukur (12 kalimat code-switching): pre-penalty 15.3%→10.6%;
  shipping config 18.5%→16.0% (repetition penalty punya harga — keputusan sadar)

**Script:**

"Sekarang masalah spesifik code-switching. Kami menemukan failure mode yang
menarik: kalau decoder sudah commit ke bahasa Indonesia, kata Inggris di dalam
kalimat dieja secara fonetis — 'basically' jadi 'basikali', 'database' jadi
'data base'. Secara fonetis masuk akal, tapi secara ortografi salah. Fix-nya
elegan: initial prompt bilingual yang menginstruksikan decoder menjaga istilah
Inggris tetap dalam ejaan Inggris. Hasilnya terukur di 12 kalimat campuran
sintetis: konfigurasi awal turun dari 15.3 ke 10.6 persen. Ada footnote yang
jujur: di konfigurasi final dengan repetition penalty, angkanya 18.5 ke 16.0 —
repetition penalty yang kami butuhkan untuk menghentikan looping di meeting
nyata ternyata mengorbankan sebagian gain priming. Itu trade-off yang kami
ambil dengan sadar dan terdokumentasi — transkrip yang looping tidak terbaca
sama sekali."

**Di baliknya:**
- Mekanisme priming: initial_prompt masuk sebagai token konteks di awal
  decoding — decoder membacanya sebagai "gaya teks yang diharapkan". Ini fitur
  resmi decoding Whisper, bukan hack.
- Kenapa kata Inggris dieja fonetis tanpa priming: training data Whisper
  untuk bahasa Indonesia jarang berisi ejaan Inggris baku — distribusi prior
  decoder condong ke ejaan fonetis begitu state-nya "Indonesia".
- Angka 10.6% adalah konfigurasi pra-penalty dan dilaporkan untuk perbandingan
  saja — bukan performa sistem final. Yang deployed adalah 16.0% — ini tertulis
  eksplisit di paper karena reviewer menanyakan.
- Decoding bahasa per-window: kami membiarkan language auto-detect per window
  (bukan dipaksa Indonesia atau Inggris) karena meeting campuran memang
  berpindah-pindah — prompt bilingual menjaga ortografi di kedua arah.

---

## SLIDE 10 — Hallucination: Anatomi Phantom dan Pertahanan Berlapis

**Isi slide:**
- Whisper mengisi audio ambigu/noise dengan frasa paling umum di training data:
  "terima kasih", "thank you for watching" — bukan transcribing, tapi guessing
- Empat lapis pertahanan: (1) VAD + adaptive noise floor — noise tidak pernah
  jadi ucapan; (2) confidence gates — lp < 0.25 atau alp < -1.2 dibuang;
  (3) filler-phrase guard — frasa high-frequency dengan confidence lemah dibuang,
  repeat memory 90 detik; (4) prompt length gating — window <2 detik decode
  tanpa priming prompt

**Script:**

"Masalah paling terkenal dari Whisper: halusinasi. Kalau audio ambigu atau
cuma noise, Whisper tidak diam — dia mengisi dengan frasa yang paling sering
muncul di data training subtitle-nya: 'terima kasih', 'thank you for watching'.
Kami menyerang ini berlapis. Satu: adaptive noise gate mencegah hiss mic jadi
ucapan sama sekali. Dua: confidence gates — setiap final membawa language
probability dan average logprob; di bawah ambang dalam, dibuang. Tiga:
filler-phrase guard — kalau teksnya frasa high-frequency DAN kedua sinyal
confidence-nya lemah, dibuang; orang yang betulan bilang 'terima kasih' dengan
jelas tetap lolos karena confidence-nya tinggi. Empat — dan ini hasil temuan
terbaru kami: priming prompt yang tadi dibilang menyelamatkan code-switching,
ternyata BACKFIRE di fragmen pendek — prompt-nya mayoritas teks Inggris, jadi
di audio pendek yang buktinya lemah, decoder jatuh ke distribusi bahasa prompt
dan mengeluarkan halusinasi Inggris. Sekarang prompt hanya dipakai untuk
window di atas 2 detik."

**Di baliknya:**
- Bukti backfire yang terukur: fragmen Indonesia 0.96 detik berisi "anda tidak
  perlu" — tanpa prompt didecode "Anda tidak berlaku" (hampir benar), dengan
  prompt jadi "And that's the other one" (halusinasi total). Ini contoh nyata
  bahwa setiap mekanisme punya failure mode — engineering itu mengukur, bukan
  berasumsi.
- Kenapa tidak filter ketat saja: speech meeting asli terkompresi codec (Zoom)
  punya confidence yang overlap dengan phantom di SEMUA sinyal — filter ketat
  membuang ucapan asli. Ini terdokumentasi di kalibrasi kami: real Zoom speech
  lp 0.28-0.73 vs phantom lp 0.18-0.31 — overlap besar.
- Prinsipnya defense-in-depth: tidak ada satu gate sempurna; tiap lapis
  menangkap kelas kegagalan berbeda dengan false-positive rendah.
- Filler guard tidak men-drop semua "terima kasih" — hanya yang lemah di KEDUA
  sinyal. Yang jelas diucapkan lolos — recall diutamakan.
- Noise floor adaptif: persentil-20 dari level blok non-speech melacak noise
  floor ruangan, gate di 3x di atasnya, dibatasi [0.002, 0.01].

---

## SLIDE 11 — Validasi: Harness Menemukan Bug Produksi Nyata

**Isi slide:**
- Streaming WER harness (pipeline produksi asli, bukan mock) mengukur
  baseline 38.3% — padahal batch single-pass 10.2%
- Investigasi menemukan DUA bug laten: noise gate makan speech pelan
  (terukur 47/79 blok audio di-zero!) + prompt backfire di fragmen pendek
- Setelah fix: streaming WER 11.0% — selisih 0.8 poin dari batch
- Tabel perbandingan: batch vs streaming per kondisi noise

**Script:**

"Slide ini cerita engineering yang kami banggakan. Untuk mengukur WER konfigurasi
final, kami membangun harness yang mengalirkan audio lewat pipeline produksi
yang sebenarnya — VAD, streaming transcriber, worker GPU — bukan mock. Hasil
pertama mengejutkan: 38 persen, padahal batch single-pass 10.2. Kami bisa saja
laporkan apa adanya — tapi angka itu tidak masuk akal dibanding pengalaman live.
Investigasi menemukan DUA bug produksi laten. Pertama — dan ini paling serius:
adaptive noise gate kami self-poisoning di audio pelan — blok speech masuk ke
histogram noise floor, estimasinya terpolusi, gate-nya saturasi, lalu MENOL-KAN
blok speech asli di tengah kalimat — terukur 47 dari 79 blok audio hilang.
Orang bersuara pelan atau mic jauh di meeting nyata kena masalah yang sama.
Kedua, prompt backfire seperti slide sebelumnya. Setelah dua-duanya difix,
streaming WER turun ke 11.0 persen — hanya 0.8 poin dari batch. Moral ceritanya:
pengukuran end-to-end yang jujur menemukan defect yang tidak pernah kelihatan
di unit test."

**Di baliknya:**
- Detail noise gate bug: intake histogram dibatasi rms < 0.02 — di stream yang
  SELURUHNYA pelan, SEMUA blok termasuk speech masuk histogram; persentil-20
  naik ke band speech; gate = 3x estimasi saturasi di cap 0.01; blok speech
  beneran (rms 0.005-0.009) di-zero. VAD lalu melihat silence buatan → end
  event palsu → fragmentasi + konten hilang.
- Fix-nya dua arah: histogram hanya menerima blok non-speech (VAD-informed),
  dan saat speech sedang berlangsung gate adaptif dinonaktifkan — hanya silence
  digital murni yang di-zero.
- Kenapa bug ini tidak kelihatan di live testing awal: mic laptop dekat
  merekam cukup hot; efeknya baru muncul di audio pelan — FLEURS read speech
  RMS ~0.008, jauh di bawah speech mic biasa. Testing menyeluruh harus
  mencakup variasi level input.
- Kenapa batch vs streaming bisa beda sama sekali: streaming memotong ucapan
  di endpoint VAD, men-decode window lebih pendek, dan menerapkan filter —
  semua interaksi ini tidak ada di single-pass. Maka streaming measurement
  memang WAJIB terpisah.
- Tabel final: clean 10.2 vs 11.0, 20dB 10.4 vs 9.1, 10dB 12.0 vs 9.5,
  0dB 30.6 vs 31.6 (batch vs streaming). Streaming kadang sedikit lebih baik
  di noise — deployed config punya repetition penalty + priming; di 0dB
  streaming sedikit lebih buruk — kuantisasi int8 + fragmentasi paling
  terasa di noise ekstrem.

---

## SLIDE 12 — Diarization: Siapa Bicara

**Isi slide:**
- Tiap ucapan final → embedding 192-dim ECAPA-TDNN ("sidik jari suara")
- Cosine similarity ke centroid per speaker: ≥0.62 gabung, kalau tidak kandidat baru
- Tiga masalah nyata yang di-engineer: phantom speakers (fix: dua sighting
  independen), same-speaker-different-tone (fix: multi-centroid 6 exemplar),
  label jumping (fix: momentum-updated centroids)
- Kenapa bukan pyannote: didesain offline (label tidak stabil di streaming) + gated

**Script:**

"Untuk tahu siapa bicara, tiap ucapan yang selesai diekstrak embeddingnya oleh
ECAPA-TDNN — vektor 192 dimensi, semacam sidik jari suara. Kalau cosine
similarity-nya ke centroid speaker yang ada di atas 0.62, ucapan itu digabung;
kalau tidak, jadi kandidat speaker baru. Ada tiga masalah nyata yang kami
temui dan selesaikan. Pertama, phantom speakers: noise dan overlap menciptakan
cluster palsu — fix-nya, speaker baru butuh dua penampakan independen sebelum
dapat label. Kedua, orang yang sama dengan nada berbeda ke-split jadi dua
cluster — ini juga dilaporkan user saat testing — fix-nya multi-centroid,
satu orang boleh punya sampai 6 exemplar. Ketiga, label yang lompat-lompat —
fix-nya centroid di-update dengan momentum supaya stabil. Kalau ditanya kenapa
tidak pakai pyannote: pyannote didesain untuk offline file processing —
labelnya tidak stabil kalau dipaksa streaming — dan modelnya gated, harus
request akses."

**Di baliknya:**
- ECAPA-TDNN: model speaker verification dari SpeechBrain — dilatih untuk
  memisahkan identitas pembicara dari konten. Time-delay neural network dengan
  channel attention — state of the art di VoxCeleb.
- Cosine similarity 0.62 dipilih dari kalibrasi: same-voice pairs umumnya
  di atas 0.6, different-voice di bawah ~0.29 (ceiling terukur) — margin lebar.
- Embedding extraction berjalan di GPU worker yang sama dengan ASR —
  terserialisasi — tidak ada contention.
- Fitur UI: rename inline, merge dua speaker (untuk kasus split), delete
  speaker phantom beserta baris transkripnya, reset total. Merge menggabungkan
  voice memory — sejak saat itu kedua suara dianggap orang yang sama.
- Embedding trust gate: ucapan yang sinyal transkripnya phantom-tier boleh
  JOIN cluster untuk display tapi tidak boleh membentuk cluster atau
  menggerakkan centroid — mencegah noise membentuk identitas.
- Dalam satu segmen VAD bisa ada pergantian pembicara tanpa jeda — dideteksi
  dengan sliding window 2 detik di dalam ucapan panjang.

---

## SLIDE 13 — Deployment Reality: Hardware Mahasiswa

**Isi slide:**
- Target: GTX 1650 Ti 4 GB VRAM (laptop mahasiswa umum)
- Footprint terukur: 2.1 GB dari 8 GB di RTX 4070 dev machine
- Capture: WASAPI loopback digital (tanpa noise ruangan), mic, atau per-app
- Fully offline — tidak ada audio yang keluar mesin

**Script:**

"Requirement deployment-nya realistis: laptop mahasiswa, bukan server. Target
kami GTX 1650 Ti dengan 4 GB VRAM — GPU yang umum di laptop gaming entry-level.
Dengan quantization int8, footprint terukur cuma 2.1 GB — masih lega.
Capture audionya fleksibel: mic langsung, atau WASAPI loopback yang menangkap
audio sistem secara digital — tanpa noise ruangan sama sekali — atau bahkan
per-aplikasi. Dan yang terpenting: fully offline. Tidak ada satu byte audio
pun yang meninggalkan mesin."

**Di baliknya:**
- WASAPI loopback: fitur Windows untuk menangkap output audio sistem secara
  digital — kualitas bit-perfect tanpa reverb/noise ruangan. Ideal untuk
  meeting online.
- Per-app capture: implementasi custom lewat native helper (ProcessLoopback.exe
  C#) karena API per-process loopback Windows butuh native code.
- CPU fallback: kalau tidak ada CUDA, sistem tetap jalan dengan int8 di CPU —
  lebih lambat tapi fungsional — graceful degradation by design.
- Model di-download sekali saat pertama run, setelah itu tidak perlu internet.

---

## SLIDE 14 — Live Operation (Screenshot)

**Isi slide:**
- Screenshot app saat live capture: partial abu-abu italic sedang berlangsung,
  baris final berlabel SPEAKER_00/01, panel speaker, waveform aktif, banner
  GPU CUDA active, latency readout

**Script:**

"Ini aplikasinya saat live capture. Yang abu-abu italic itu partial draft yang
masih rewrite — user langsung melihat sistem mendengar. Yang solid itu final
segment, sudah berlabel speaker. Panel kiri bawah menampilkan speaker yang
terdeteksi — bisa rename inline, merge, atau delete. Waveform menunjukkan
capture aktif. Di header ada latency readout rolling — angka yang sama yang
kami pakai untuk measurement di paper."

*(Kalau kondisi memungkinkan: live demo 2 menit jauh lebih kuat dari screenshot —
putar audio meeting dan tunjukkan partial→final terjadi live.)*

**Di baliknya:**
- Partial italic abu-abu vs final solid: affordance visual yang disengaja —
  user testing awal menunjukkan tanpa indikator live, user tidak yakin sistem
  mendengar.
- Latency readout adalah rolling mean finalization latency — bukan dekorasi,
  dia instrumen measurement yang sama dengan yang dipakai di paper.
- Frontend vanilla JS + websocket, backend FastAPI — dependency minimal,
  sengaja untuk deployment offline.

---

## SLIDE 15 — Evaluation: Measured, Not Claimed

**Isi slide:**
- Tabel utama: kondisi | batch pre-penalty | streaming deployed
  clean 10.2/11.0, 20dB 10.4/9.1, 10dB 12.0/9.5, 0dB 30.6/31.6
- Live latency mean 252.8 ms (range 194-350), RTF 0.046
- Overlap 85.3% WER — dominant failure mode (sebutkan sendiri!)

**Script:**

"Semua angka di project ini terukur, bukan klaim. Tabel ini membandingkan dua
seri pengukuran: batch offline konfigurasi awal, dan streaming end-to-end
konfigurasi final yang benar-benar di-deploy. Untuk clean speech, streaming
11 persen — hanya 0.8 poin dari batch 10.2 — membuktikan streaming wrapper
kami hampir tidak mengorbankan akurasi. Di noise ringan sampai sedang,
streaming malah sedikit lebih baik — konfigurasi deployed punya repetition
penalty dan priming. Di noise ekstrem 0 dB, keduanya degrade ke sekitar 31
persen — itu memang kondisi brutal, noise sekeras speech. Latency live
terukur mean 252.8 milidetik. Dan satu yang kami akui terbuka: overlapping
speech — dua orang bicara bersamaan — WER 85 persen. Itu dominant failure
mode kami, penyelesaiannya butuh speech separation — future work, bukan
pura-pura tidak ada."

**Di baliknya:**
- 0 dB SNR artinya noise sekeras speech — bahkan manusia kesulitan. Konteks
  penting kalau dosen kaget dengan angka 30%.
- Kenapa batch noise 10dB (12.0) lebih buruk dari streaming (9.5)? Sampel
  kecil — 10 klip — dan perbedaan config; beda 1-2 poin itu dalam noise
  statistik. Jangan overclaim — jawab "no significant difference at n=10".
- Overlap: Whisper dilatih single-speaker — dua suara bersamaan saling
  mencemari spectrogram. Solusi: speech separation upstream (misalnya
  ConvTasNet) — di luar scope project.
- Speaker attribution: 3/3 boundary terdeteksi, 0 false positive, error
  boundary 0.03-0.9 detik di kalibrasi concatenated pairs.

---

## SLIDE 16 — User Testing: 8 Mahasiswa Nyata

**Isi slide:**
- Mean 4.17/5 (11 item Likert), usefulness tertinggi 4.50, accuracy terendah 3.88
- Konsistensi: rating user dan WER teknis sepakat
- 2 user independen minta meeting summarization → future work

**Script:**

"Kami uji ke 8 mahasiswa target nyata. Overall mean 4.17 dari 5. Tertinggi:
usefulness untuk mahasiswa — 4.50. Terendah: accuracy — 3.88. Dan itu justru
membuat kami percaya evaluasinya jujur: user dan pengukuran teknis sepakat —
accuracy memang titik terlemah sistem, dan user merasakannya juga. Semua
peserta berhasil startup dan export tanpa bantuan, tidak ada yang bingung
membedakan draft partial dengan final. Dua user independen meminta fitur
rangkuman meeting — itu masuk future work kami."

**Di baliknya:**
- Satu respon non-mahasiswa di-exclude dari analisis — target population
  memang mahasiswa.
- Observasi task dilaporkan apa adanya: rename speaker diselesaikan sebagai
  langkah yang diarahkan task script — discoverability spontan tidak dinilai.
  Tidak overclaim — reviewer mengapresiasi kejujuran metodologis.
- Accuracy terendah konsisten dengan 10-16% WER teknis — satu kesalahan per
  6-10 kata memang terasa bagi user.
- Negative feedback mayoritas: kata salah eja, speaker kadang salah label,
  split speaker — semua sudah terdokumentasi sebagai limitasi.

---

## SLIDE 17 — Limitations: Kami Tahu Sebelum Ditanya

**Isi slide:**
- Overlapping speech 85.3% WER — butuh speech separation (future)
- ~10% residual error di clean speech — accuracy rating terendah user
- Hallucination di noise berat: dimitigasi berlapis, tidak dihilangkan
- Speaker attribution drift kalau satu orang mengubah nada drastis
- Latency ~0.25-1 detik inheren di windowed streaming — tidak zero-latency
  seperti RNN-T native
- Benchmark: read speech + synthetic code-switching, bukan meeting spontan

**Script:**

"Limitasinya kami sebutkan sendiri. Pertama dan terbesar: overlapping speech —
85 persen WER — penyelesaiannya speech separation, di luar scope. Kedua, masih
ada sekitar 10 persen error residual bahkan di clean speech — konsisten dengan
rating accuracy user. Ketiga, halusinasi di noise berat kami mitigasi berlapis
tapi tidak hilang total. Keempat, speaker attribution bisa drift kalau orang
mengubah nada drastis. Kelima, latency seperempat sampai satu detik itu inheren
di windowed streaming — sistem RNN-T streaming-native bisa lebih rendah tapi
tidak ada yang sekuat Whisper untuk kualitas multilingual. Terakhir, benchmark
kami memakai read speech dan code-switching sintetis — bukan meeting spontan —
itu kami nyatakan terbuka di report."

**Di baliknya:**
- Strategi defense: kelompok yang dibantai adalah yang overclaim. Menyebutkan
  limitasi duluan mencabut amunisi gotcha dosen DAN menunjukkan maturity.
  Kalau digali, jawab dengan mitigation plan — bukan defensif.
- RNN-T (recurrent neural network transducer) adalah arsitektur streaming-native
  — dipakai production systems seperti Google — tapi model open multilingual
  sekelas Whisper tidak tersedia dalam bentuk RNN-T.

---

## SLIDE 18 — Closing

**Isi slide:**
- 4 poin ringkasan + "Thank you — questions welcome"

**Script:**

"Ringkasnya: kami membangun transkripsi bilingual real-time dengan speaker
diarization, sepenuhnya offline di hardware consumer. Streaming-nya kami
rekayasa di atas model yang tidak streaming-native — partial-to-final dengan
teks stabil. Setiap keputusan desain berbasis pengukuran — model sweep, WER,
RTF, latency — bahkan measurement harness kami menemukan dan memperbaiki dua
bug produksi laten. Future work jelas: rangkuman meeting yang diminta user,
dan speech separation untuk overlap. Terima kasih — kami siap menjawab."

*(30 detik. Tutup percaya diri, lalu diam — biarkan dosen mulai bertanya.)*

---

# Appendix — Pertanyaan Killer yang Mungkin Muncul

**"Kenapa tidak pakai model streaming-native saja?"**
Tidak ada model streaming-native open-source yang kualitas multilingualnya
mendekati Whisper untuk Indonesia-Inggris. Trade-off kami: ambil kualitas
Whisper, bayar dengan engineering streaming wrapper — dan latency 252 ms
yang kami capai jauh di bawah ambang persepsi user untuk caption.

**"WER 10% itu bagus atau jelek?"**
Konteks: untuk bahasa Indonesia read speech, ini mendekati state of the art
open-source — satu kesalahan per 10 kata. Untuk caption meeting, di mana user
bisa mengoreksi dari konteks, sudah sangat usable — dan user testing setuju
(usefulness 4.50).

**"Bagaimana kalau dua orang bicara persis bersamaan?"**
Itu failure mode terbesar kami — 85% WER. Whisper dilatih single-speaker.
Solusinya speech separation upstream — future work yang kami akui terbuka.

**"Datanya ke mana? aman tidak?"**
Tidak ke mana-mana. Semua inference lokal — tidak ada satu byte audio atau
teks yang keluar mesin. Model didownload sekali, setelah itu tidak perlu
internet. Itu selling point utama.

**"Kenapa tidak pyannote untuk diarization?"**
Dua alasan: pyannote didesain offline — clustering-nya global per-file,
label speaker tidak stabil kalau dipaksa streaming; dan modelnya gated —
harus request akses manual. Kami butuh online clustering dengan label stabil.

**"Berapa lama bisa jalan? memory leak?"**
Ring buffer bounded 35 detik per channel, transkrip di memori session saja,
tidak ada akumulasi struktur tak terbatas selain transkrip itu sendiri.
Worker thread tunggal dengan antrian prioritas terbatas.

**"Kenapa repetition penalty kalau mengorbankan code-switching?"**
Tanpa penalty, decoder looping di meeting panjang nyata — transkrip tidak
terbaca sama sekali. Dengan penalty, code-switching turun dari potensi 10.6
ke 16.0% tapi transkrip tetap utuh. Looping itu catastrophic failure; 16%
itu degradasi graceful. Pilihan jelas, dan terdokumentasi.

**"Noise gate-nya pernah bermasalah? bagaimana ketemunya?"**
Ya — self-poisoning di audio pelan, ditemukan oleh streaming WER harness
kami sendiri. Terukur 47 dari 79 blok audio di-zero di klip quiet. Fix-nya:
histogram noise hanya menerima blok non-speech, dan gate adaptif dinonaktifkan
selama speech berlangsung. Ini contoh measurement-driven debugging — cerita
ini justru bagus diceritakan kalau ditanya proses validasi.
