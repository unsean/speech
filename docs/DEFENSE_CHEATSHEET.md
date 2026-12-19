# Defense Cheat Sheet — Penjelasan Lengkap Project

Dokumen internal tim untuk persiapan presentasi. Bahasa sengaja dibuat
sesederhana mungkin, tapi semua fakta teknis sudah diverifikasi ke paper/repo
resmi Whisper dan kode project kita sendiri.

---

## 0. Big picture — sistem ini apa

```
Suara meeting (mic / system audio / per-app)
      |
      v
1. VAD (Silero)    -> deteksi "ada orang ngomong atau enggak"
      |
      v
2. Whisper         -> suara jadi teks (streaming: partial + final)
   large-v3-turbo
      |
      v
3. ECAPA-TDNN      -> sidik jari suara -> label ini Speaker berapa
      |
      v
Browser UI         -> transkrip real-time, per pembicara
```

Tiga model AI berbeda, masing-masing satu kerjaan. Ini penting: sistem kita
BUKAN satu model raksasa, tapi pipeline tiga spesialis.

---

## 1. Arsitektur Whisper large-v3-turbo — inti yang pasti digali dosen

### 1.1 Input: audio jadi gambar

Whisper tidak mendengar gelombang suara langsung. Audio diubah dulu:

- Audio dipotong/dinormalisasi jadi window **30 detik** (padding silence kalau
  kurang) pada sample rate 16 kHz.
- Diubah menjadi **log-Mel spectrogram dengan 128 mel bins** (ini peningkatan
  dari v1/v2 yang cuma 80 bins — v3 dan turbo pakai 128, resolusi frekuensi
  lebih halus).
- Hasilnya "gambar" 2D: sumbu X = waktu (3000 frame), sumbu Y = frekuensi
  (128 bin). Spektrum ini yang masuk ke model.

### 1.2 Convolutional stem (2 layer)

Sebelum transformer, ada stem kecil:
- Conv1d (3x3, stride 1) + GELU — ekstraksi fitur lokal
- Conv1d (3x3, stride 2) + GELU — **downsampling 2x**: 3000 frame jadi 1500
  frame, masing-masing vector selebar 1280 dimensi (d_model)

### 1.3 Encoder — 32 layer transformer (UTUH dari large-v3)

- 32 blok self-attention **bidirectional** (tiap frame boleh melihat semua
  frame lain — konteks penuh), width 1280, 20 attention heads.
- Posisi di-encode pakai sinusoidal positional embeddings.
- Tugas encoder: memahami audio — fonem, intonasi, konteks akustik.
  **Ini bagian paling berat secara komputasi pemahaman, tapi hanya jalan
  SEKALI per window.**

### 1.4 Decoder — CUMA 4 layer (di sinilah bedanya turbo)

- large-v3 asli: decoder **32 layer**. Turbo: decoder **4 layer**.
- Decoder autoregressive: menghasilkan teks token demi token. Tiap token
  melihat (a) token-token sebelumnya (causal masked self-attention — tidak
  boleh intip masa depan) dan (b) output encoder via cross-attention.
- Karena autoregressive, decoder jalan **sekali per token** — satu kalimat
  bisa 100-300 token, artinya decoder dieksekusi 100-300x per window!

**INI KUNCI KENAPA TURBO CEPAT — hafalkan baik-baik:**

> Encoder jalan 1x per window. Decoder jalan 100-300x per window (per token).
> Jadi bottleneck kecepatan itu DECODER, bukan encoder. Memangkas decoder
> 32 -> 4 layer memangkas ~8x kerja per token, parameter turun
> 1550M -> 809M, sedangkan encoder yang memahami audio tetap utuh.
> Hasilnya: kecepatan naik drastis, akurasi turun sedikit sekali.

### 1.5 Bagaimana turbo dibuat — KOREKSI PENTING

Turbo **BUKAN hasil distillation** (jangan salah ngomong di depan dosen):

- OpenAI mengambil large-v3, **memangkas (pruning)** decoder 32 -> 4 layer,
  lalu **fine-tuning 2 epoch tambahan** pada data transkripsi multilingual
  yang sama dengan training large-v3.
- Ini *terinspirasi* paper Distil-Whisper yang menunjukkan decoder kecil
  bisa mempertahankan akurasi — tapi turbo sendiri fine-tune biasa,
  bukan distillation.
- Konsekuensi: turbo bagus untuk **transcription**, tapi TIDAK bagus untuk
  translation task (data translasi dibuang saat fine-tune). Tidak masalah
  buat kita — use case kita murni transcription.
- Performa turbo lintas bahasa kira-kira setara large-v2, dan di FLEURS
  (audio bersih) performanya kuat — konsisten dengan hasil benchmark kami.

### 1.6 Multitask token format

Decoder dikondisikan pakai special tokens: bahasa, task (transcribe vs
translate), timestamps on/off. Satu model bisa banyak tugas — ini salah satu
inovasi Whisper di masanya.

### 1.7 Training data asli

Whisper dilatih pada **680 ribu jam** audio multilingual weakly-supervised
dari internet — termasuk Bahasa Indonesia. Skala data ini yang membuatnya
robust ke noise, aksen, dan kualitas audio jelek — jauh di atas model yang
dilatih dataset bersih saja.

---

## 2. Kenapa large-v3-turbo dan bukan yang lain

### 2.1 Vs saudaranya sendiri (tiny/base/small/medium/large) — BUKTI KAMI

Benchmark FLEURS Bahasa Indonesia (data kami sendiri, bukan klaim):

| model          | WER Indonesia | verdict                        |
|----------------|---------------|--------------------------------|
| tiny/base      | 37-44%        | tidak usable, langsung coret   |
| small          | 17.4%         | masih terlalu banyak salah     |
| medium         | 10.9%         | lumayan                        |
| large-v3-turbo | 10.2%         | terbaik DAN RTF lebih baik     |

Turbo menang dua-duanya: akurasi terbaik, kecepatan terbaik. Pilihan
berbasis data.

### 2.2 Vs large-v3 asli

Akurasi beda tipis, tapi large-v3 terlalu lambat/berat untuk real-time di
GPU consumer 4GB (GTX 1650 Ti target deployment). Requirement kami
real-time — large-v3 gagal requirement itu.

### 2.3 Vs model streaming-native (RNN-T/Transducer)

- RNN-T memang dirancang streaming, tapi untuk **code-switching
  Indonesia-Inggris** tidak ada checkpoint open-source yang kuat. Whisper
  unggul jauh di multilingual.
- Kami pilih akurasi terbaik, lalu REKAYASA streaming-nya sendiri
  (sliding window + local agreement) — trade-off latency 1-2 detik yang
  acceptable untuk caption meeting.

### 2.4 Vs API cloud (Google/Azure/AWS)

- Biaya per menit — tidak gratis untuk pemakaian kuliah panjang
- Butuh internet stabil; data meeting keluar ke cloud (privacy)
- Tidak bisa dikustomisasi untuk bilingual code-switching
- Solusi kami: offline penuh, gratis, data tidak pernah keluar laptop

---

## 3. int8_float16 — quantization

Parameter model aslinya float32 (32 bit per angka). int8_float16 artinya
sebagian besar komputasi memakai integer 8-bit (dibulatkan), sisanya float
16-bit.

- 4x lebih hemat memori, jauh lebih cepat di tensor core
- Error pembulatan kecil hampir tidak pernah mengubah token yang menang —
  akurasi praktis sama
- WAJIB di GTX 1650 Ti 4GB: tanpa quantization model tidak muat/tidak
  real-time. Analoginya kalkulator 2 digit desimal vs 10 digit — sedikit
  beda, tapi cukup benar untuk keputusan akhir.

## Beam size

- Greedy = ambil token terbaik tiap langkah
- Beam 2 = pelihara 2 hipotesis paralel, pilih total probabilitas terbaik
- Kami: beam 2 untuk FINAL pass (akurasi), beam 1 untuk partial (draft yang
  akan ditulis ulang — kecepatan lebih penting)

## repetition_penalty = 1.1

Whisper kadang loop ("terima kasih terima kasih terima kasih...") terutama
di noise/hening. Token yang sudah muncul probabilitasnya dibagi 1.1 ->
looping jadi jarang. Fix empiris dari masalah nyata saat testing.

---

## 4. Streaming state machine — kontribusi teknis utama project

**Whisper BUKAN model streaming** — dia butuh window audio lengkap. Kami
yang mengubahnya jadi streaming dengan 3 teknik:

1. **Sliding window membesar**: selama orang masih ngomong, transkripsi
   ulang dari awal utterance sampai "sekarang" tiap 1.4 detik ucapan baru.
   Kata awal tidak pernah kepotong.
2. **Partial -> final**: tiap re-transkripsi = draft (teks abu-abu). Saat
   VAD bilang utterance selesai -> satu FINAL pass dengan konteks audio
   lengkap -> lebih akurat -> permanen.
3. **Local agreement**: prefix yang stabil antar-hipotesis "dikunci"
   visualnya; hanya ekor yang berubah. Teks tidak lompat-lompat.

### Bilingual prompt — fix code-switching terukur

Masalah nyata: kalau Whisper mengira bahasanya Indonesia, kata Inggris
dieja fonetis: "basically" -> "basikali". Fix:
initial_prompt bilingual yang mengingatkan decoder keep English as
English.

**ANGKA RESMI DARI REPORT (pakai ini, jangan angka lain):**
- Konfigurasi awal (tanpa repetition penalty): priming menurunkan WER
  15.3% -> 10.6% (~31% relatif)
- Konfigurasi shipping sekarang: 18.5% -> 16.0% (~13.5% relatif)

**Dan ada nuansa penting yang justru BAGUS untuk defense:** repetition
penalty 1.1 ternyata MEMPERBURUK WER code-switching (10.6% -> 16.0%
primed). Kami tetap mempertahankannya karena repetition loops di
meeting nyata membuat transkrip TIDAK TERBACA — ketersediaan sistem
nyata lebih penting dari angka synthetic. Trade-off ini didokumentasikan
jujur di report — kalau dosen nanya "kenapa kalian keep setting yang
memperburuk WER", jawab persis itu: engineering trade-off yang sadar,
bukan kebodohan. Ini menunjukkan maturity.

---

## 5. Silero VAD — satpam di pintu

Model kecil yang tiap 30ms menjawab: "ini suara manusia atau bukan?"
(probabilitas 0-1, threshold kami 0.5).

Fungsi ganda:
1. Menghemat GPU — Whisper tidak dipanggil untuk hening/noise (yang juga
   memicu halusinasi)
2. Endpointing: hening >= 450ms = utterance selesai -> final transcript.
   Angka 450ms hasil tuning: 600ms terasa lambat, di bawah 400ms kalimat
   kepotong jeda natural orang ngomong.

---

## 6. ECAPA-TDNN — sidik jari suara (diarization)

**Apa:** neural network (time-delay layers + channel attention + statistics
pooling) yang memetakan potongan suara satu orang menjadi vector 192 dimensi
— "voice fingerprint". Orang sama -> vector berdekatan (cosine similarity
tinggi), orang beda -> jauh.

**Cara kerja:** tiap utterance selesai -> extract embedding -> cosine
similarity ke centroid tiap speaker. Di atas 0.62 -> orang yang sama.
Di bawah -> kandidat speaker baru.

**Tiga masalah nyata yang kami solve:**
1. **Phantom speaker explosion**: noise/overlap dulu memunculkan puluhan
   speaker palsu. Fix: speaker baru harus "terlihat" 2x independen dulu.
2. **Same-speaker-different-tone** (dikeluhkan user U3!): satu orang
   intonasi beda bisa tercluster terpisah. Fix: multi-centroid — satu
   speaker boleh punya sampai 6 exemplar.
3. **Label tidak stabil**: centroid di-update momentum 0.7 — pelan-pelan,
   label tidak lompat-lompat.

**Kenapa bukan pyannote** (standar industri): (1) pipeline-nya offline —
re-cluster per chunk bikin label lompat-lompat; (2) modelnya gated di
HuggingFace, perlu token. SpeechBrain ECAPA-TDNN terbuka, works out-of-box.

---

## 7. Capture audio

Tiga mode: mic (sounddevice), system audio (WASAPI loopback), per-app
(ProcessLoopback.exe — C#). Internal selalu mono float32 16 kHz.

---

## 8. Pertanyaan killer + jawaban

**"Apakah model ini tepat untuk kasus kalian?"**
Tepat, tiga alasan terukur: (1) use case code-switching Indonesia-Inggris —
Whisper dilatih 680rb jam multilingual termasuk Indonesia; (2) requirement
real-time di hardware consumer — turbo + int8 RTF < 1 di GPU 4GB;
(3) privacy/offline — meeting kampus data internal. Semua kami ukur.

**"Kenapa decoder boleh dipangkas 32 -> 4?"**
Karena kerja pemahaman audio ada di encoder (jalan 1x per window), sedangkan
decoder (jalan per token) sebagian besar language modeling yang redundant.
OpenAI memangkas lalu fine-tune 2 epoch — akurasi nyaris sama, kecepatan
~8x. Ini trade-off yang persis cocok dengan kebutuhan real-time kami.

**"Kenapa int8 akurasinya tidak jatuh?"**
Error pembulatan kecil di weights hampir tidak pernah mengubah argmax token.
Dibuktikan juga oleh benchmark kami yang dijalankan dalam konfigurasi
ter-quantize.

**"Apa limitasi sistem?"** — jawab jujur:
1. Akurasi ~90% — masih ada salah kata (user testing confirm: accuracy
   skor terendah 3.88/5)
2. Whisper tetap bisa halusinasi di audio sangat noise — kami mitigasi
   (VAD + repetition penalty), tidak eliminasi
3. Diarization drift untuk nada bicara berubah (ditemukan user U3)
4. Latency 1-2 detik inherent dari windowed approach
5. Turbo melemah di task translation — tidak relevan buat kami, tapi
   kami tahu batasannya

**"Inovasi/kontribusi kalian apa?"**
1. Streaming state machine di atas model non-streaming (sliding window,
   local agreement, partial->final)
2. Bilingual decoder priming — WER code-switching turun 15.3% -> 10.6%
   (pre-penalty) / 18.5% -> 16.0% (konfigurasi shipping), plus keputusan
   trade-off repetition penalty yang didokumentasikan jujur
3. Online speaker clustering yang stabil (anti-phantom confirmation,
   multi-centroid)
4. Evaluasi end-to-end terukur: FLEURS, code-switch sintetis, noise,
   latency, user testing 8 peserta (mean 4.17/5)

---

## Tips defense terakhir

SELALU jawab pakai angka. Dosen membantai kelompok yang jawab "karena
bagus, Pak". Kita punya WER 10.2%, RTF, 14.4->9.0%, 4.17/5. Jawaban
berbasis angka tidak bisa dibantai.
