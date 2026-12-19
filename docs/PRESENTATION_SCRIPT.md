# Script Presentasi — Real-time Bilingual Meeting Transcription

Target durasi: ~12 menit + Q&A. Pembagian per orang (5 anggota, sesuaikan):

- **Pembicara 1**: Slide 1-3 (intro, problem, sistem overview) — ~2.5 menit
- **Pembicara 2**: Slide 4-5 (arsitektur Whisper, kenapa turbo) — ~2.5 menit
- **Pembicara 3**: Slide 6-7 (streaming engineering, code-switching) — ~2.5 menit
- **Pembicara 4**: Slide 8-9 (diarization, deployment) — ~2 menit
- **Pembicara 5**: Slide 10-13 (evaluasi, user testing, limitasi, closing) — ~2.5 menit

Aturan main: JANGAN baca slide. Slide itu buat audience, script ini buat
kalian hafal intinya — bukan dihafal kata per kata, tapi alurnya.

---

## SLIDE 1 — Title

**Yang diucapkan:**

"Selamat pagi/siang Pak. Kami kelompok [nomor], dan project kami adalah
sistem transkripsi meeting real-time untuk percakapan campuran Bahasa
Indonesia dan Inggris — lengkap dengan identifikasi siapa bicara, dan
berjalan offline di laptop consumer biasa. Perkenalkan, saya X, ini tim
saya Y, Z..."

*(15-20 detik. Jangan lama-lama.)*

---

## SLIDE 2 — Problem & Motivasi

**Yang diucapkan:**

"Konteksnya begini, Pak. Kuliah dan meeting online di Indonesia itu hampir
selalu campur dua bahasa — Bahasa Indonesia diselipin istilah Inggris.
Tools transkripsi yang ada, seperti caption bawaan Zoom, itu satu: sering
salah di bahasa Indonesia, dua: biasanya cloud-based jadi data meeting
keluar dan ada biaya, tiga: tidak tahu siapa yang bicara.

Jadi pertanyaan project kami: bisakah kami membangun transkripsi real-time
yang akurat untuk code-switching Indonesia-Inggris, tahu siapa bicara,
dan jalan offline di hardware mahasiswa — bukan server."

**Kalau ditanya kenapa ini penting:** "Karena use case-nya nyata, Pak —
mahasiswa butuh catatan kuliah online, dan data meeting institusi
seharusnya tidak keluar ke cloud pihak ketiga."

*(~1 menit)*

---

## SLIDE 3 — System Overview

**Yang diucapkan:**

"Ini arsitektur besarnya. Sistem kami BUKAN satu model raksasa, tapi
pipeline tiga spesialis. Audio masuk dari mic atau system audio laptop.
Pertama, VAD — voice activity detection — menyaring mana suara manusia
mana bukan, sekaligus mendeteksi kapan satu kalimat selesai. Kedua,
Whisper mengubah suara jadi teks — dan karena Whisper sebenarnya bukan
model streaming, kami membangun state machine di atasnya supaya teks
muncul sambil orang masih bicara. Ketiga, tiap kalimat yang selesai
diekstrak sidik jari suaranya oleh ECAPA-TDNN, lalu di-clustering untuk
menentukan ini Speaker satu, dua, atau tiga. Semuanya tampil real-time
di browser."

**Kalau ditanya kenapa pipeline bukan satu model end-to-end:**
"Tidak ada satu model end-to-end yang kuat untuk code-switching
Indonesia-Inggris sekaligus diarization, Pak. Pipeline spesialis membuat
tiap komponen bisa kami evaluasi dan optimasi terpisah — dan itu kami
lakukan, nanti ada angkanya."

*(~1 menit)*

---

## SLIDE 4 — Arsitektur Whisper (INI SLIDE PALING RAWAN — kuasai)

**Yang diucapkan:**

"Sekarang bagian intinya: Whisper itu apa dan bagaimana kerjanya. Whisper
adalah encoder-decoder Transformer. Audio 30 detik pertama-tama diubah
menjadi log-Mel spectrogram — bisa dibayangkan sebagai gambar dua dimensi,
sumbu X waktu, sumbu Y frekuensi, seratus dua puluh delapan mel bins.

Encoder — tiga puluh dua layer self-attention — memproses gambar itu
menjadi representasi padat. Encoder ini bidirectional: tiap frame boleh
melihat semua frame lain. Tugasnya memahami audio: fonem, intonasi,
konteks.

Decoder kemudian menghasilkan teks token demi token, autoregressive.
Tiap token melihat dua hal: token-token sebelumnya, dan output encoder
lewat cross-attention. Karena autoregressive, decoder ini jalan sekali
per token — satu kalimat bisa seratus sampai tiga ratus token."

**Kunci yang harus keluar dari mulut kalian (ini yang membedakan kalian
paham atau hafalan):**

"Dan ini poin pentingnya, Pak: encoder jalan CUMA SEKALI per window audio,
tapi decoder jalan RATUSAN KALI — sekali per token. Jadi bottleneck
kecepatan itu decoder, bukan encoder. Fakta ini yang jadi dasar keputusan
arsitektur kami di slide berikutnya."

*(~1.5 menit. Ini slide terpenting — jangan buru-buru.)*

---

## SLIDE 5 — Kenapa large-v3-turbo

**Yang diucapkan:**

"Model yang kami pakai bukan large-v3 asli, tapi large-v3-turbo. Bedanya:
OpenAI memangkas decoder dari tiga puluh dua layer menjadi empat layer,
lalu fine-tune dua epoch. Encoder tetap utuh tiga puluh dua layer.
Parameter turun dari satu setengah miliar menjadi delapan ratus sembilan
juta."

**(hafalkan ini — jangan sampai salah sebut 'distillation'):**

"Perlu kami tegaskan: ini BUKAN distillation — ini pruning plus
fine-tuning. Terinspirasi oleh paper Distil-Whisper yang menunjukkan
decoder kecil bisa mempertahankan akurasi, karena kerja pemahaman audio
itu ada di encoder, sedangkan decoder sebagian besar language modeling
yang redundant."

"Tapi kami tidak memilih berdasarkan klaim OpenAI. Kami benchmark sendiri
di FLEURS Bahasa Indonesia: tiny dan base langsung kami coret — error
empat puluh persen. Small tujuh belas persen. Medium sepuluh koma sembilan.
Turbo sepuluh koma dua persen — akurasi terbaik, DAN kecepatannya juga
terbaik. Jadi ini keputusan berbasis data."

**Antisipasi pertanyaan "kenapa bukan large-v3 asli yang lebih akurat?":**
"Akurasi beda tipis, Pak, tapi large-v3 tidak memenuhi requirement
real-time di GPU consumer empat giga. Turbo memenuhi. Requirement kami
adalah real-time di hardware mahasiswa — bukan akurasi tertinggi di atas
kertas."

**Antisipasi "kenapa bukan RNN-T yang memang streaming?":**
"Tidak ada checkpoint open-source RNN-T yang kuat untuk code-switching
Indonesia-Inggris, Pak. Kami pilih akurasi terbaik, lalu rekayasa
streaming-nya sendiri — itu bagian kontribusi kami, slide berikutnya."

*(~2 menit)*

---

## SLIDE 6 — Streaming Engineering (kontribusi utama)

**Yang diucapkan:**

"Ini bagian yang kami bangun sendiri. Whisper itu sebenarnya BUKAN model
streaming — dia butuh window audio lengkap. Kami mengubahnya jadi
streaming dengan tiga teknik.

Pertama, sliding window yang membesar: selama orang masih bicara, kami
transkripsi ulang dari awal kalimat sampai 'sekarang', tiap satu koma
empat detik ucapan baru. Kata-kata awal tidak pernah terpotong.

Kedua, partial lalu final: tiap re-transkripsi menghasilkan draft yang
terlihat sebagai teks abu-abu. Saat VAD mendeteksi kalimat selesai, satu
final pass dengan konteks audio lengkap menghasilkan transkrip definitif
— lebih akurat, karena melihat kalimat utuh.

Ketiga, local agreement: kami bandingkan hipotesis berurutan, dan bagian
yang stabil dikunci visualnya — hanya ekor kalimat yang masih berubah.
Jadi teksnya tidak lompat-lompat dan tidak bikin pusing pembaca."

*(~1.5 menit)*

---

## SLIDE 7 — Code-switching fix (inovasi terukur)

**Yang diucapkan:**

"Masalah unik use case kami: code-switching. Kami menemukan bahwa kalau
Whisper mengira bahasanya Indonesia, kata Inggris dieja fonetis —
'basically' menjadi 'basikali'.

Solusinya elegan dan murah: kami beri initial prompt bilingual yang
menginstruksikan decoder untuk menjaga kata Inggris tetap Inggris.
Hasilnya terukur: WER turun dari lima belas koma tiga menjadi sepuluh
koma enam persen — hampir sepertiga error hilang.

Dan di sini ada satu temuan jujur yang kami dokumentasikan: repetition
penalty yang kami butuhkan untuk mencegah halusinasi looping di meeting
nyata ternyata mengorbankan sebagian akurasi code-switching. Kami tetap
mempertahankannya, karena transkrip yang looping itu TIDAK TERBACA sama
sekali — sistem yang usable di dunia nyata lebih penting daripada angka
synthetic yang cantik. Trade-off ini kami tulis apa adanya di report."

**Kalau dosen gali "kenapa keep setting yang memperburuk WER?":**
jawab persis seperti di atas — itu keputusan sadar, ada datanya, dan
justru menunjukkan kalian engineer yang jujur, bukan penjual angka.

**Kalau ditanya "kenapa tidak training/fine-tune sendiri?":**
"Fine-tune perlu dataset code-switching berlabel yang tidak tersedia
publik dan compute yang besar, Pak. Prompt priming ini zero-cost dan
terbukti efektif secara empiris."

*(~1 menit)*

---

## SLIDE 8 — Speaker Diarization

**Yang diucapkan:**

"Untuk tahu siapa bicara, kami pakai ECAPA-TDNN — neural network yang
memetakan potongan suara menjadi vector seratus sembilan puluh dua
dimensi, semacam sidik jari suara. Orang yang sama menghasilkan vector
berdekatan. Tiap kalimat selesai, kami hitung cosine similarity ke
centroid tiap speaker — di atas nol koma enam dua, orang yang sama.

Di sini ada tiga masalah nyata yang kami selesaikan. Pertama, phantom
speakers — noise dan overlap dulu memunculkan puluhan speaker palsu.
Solusinya: speaker baru harus terlihat dua kali independen dulu sebelum
dianggap ada. Kedua, satu orang yang intonasinya berubah bisa ter-cluster
terpisah — solusinya multi-centroid, satu speaker boleh punya beberapa
exemplar. Ketiga, label yang lompat-lompat — solusinya update centroid
secara momentum supaya stabil."

**Kalau ditanya kenapa bukan pyannote:** "Dua alasan, Pak: pipeline
pyannote dirancang offline — re-clustering per chunk membuat label tidak
stabil di streaming. Dan modelnya gated di HuggingFace perlu token,
sedangkan SpeechBrain terbuka."

*(~1.5 menit)*

---

## SLIDE 9 — Deployment & Quantization

**Yang diucapkan:**

"Sistem ini harus jalan di laptop mahasiswa — target kami GTX 1650 Ti,
VRAM empat gigabyte. Model delapan ratus sembilan juta parameter tidak
muat tanpa quantization. Kami pakai int8 float16: sebagian besar
komputasi memakai integer delapan bit — empat kali lebih hemat memori
dan jauh lebih cepat di tensor core.

Kenapa akurasinya tidak jatuh? Karena error pembulatan kecil di weights
hampir tidak pernah mengubah keputusan token akhir. Dan ini bukan klaim
— benchmark kami dijalankan dalam konfigurasi ini."

**Kalau ditanya kenapa tidak CPU saja:** "Kami tes — CPU tidak mencapai
real-time untuk model sebesar ini, Pak. GPU consumer adalah sweet spot."

*(~1 menit)*

---

## SLIDE 10 — Hasil Evaluasi Teknis

**Yang diucapkan:**

"Sekarang buktinya — semua angka ini terukur, bukan klaim. Akurasi:
WER sepuluh koma dua persen di FLEURS Indonesia, dengan turbo berjalan
dua puluh dua kali lebih cepat dari real-time. Latency: teks partial
muncul satu setengah detik setelah orang mulai bicara, dan final
kurang dari satu detik setelah selesai bicara. Memory: cuma dua koma
satu giga VRAM dari delapan giga. Noise: sistem degradasi graceful —
sampai sepuluh dB masih bagus, di nol dB error naik ke tiga puluh persen
— dan kelemahan terbesar kami: dua orang bicara bersamaan, delapan puluh
lima persen error. Itu future work — speech separation. Speaker
attribution: semua transisi speaker terdeteksi tanpa false positive."

*(~1.5 menit. Slide ini HARUS ada tabel/angka — dosen suka angka.
Kuncinya: sebutkan kelemahan overlap SENDIRI sebelum dosen menemukannya
— itu mengambil alih narasinya.)*

---

## SLIDE 11 — User Testing

**Yang diucapkan:**

"Terakhir, sistem ini kami uji ke delapan mahasiswa pengguna target
sesungguhnya — satu respon non-mahasiswa kami exclude. Rata-rata
keseluruhan empat koma satu tujuh dari lima. Yang menarik: usefulness
skor tertinggi — empat setengah — tapi accuracy skor terendah, tiga
koma delapan delapan.

Dan ini penting, Pak: skor accuracy terendah itu KONSISTEN dengan WER
teknis kami — user dan measurement mengatakan hal yang sama. Itu menurut
kami justru memvalidasi evaluasi kami: evaluasinya jujur.

Feedback kualitatif juga actionable: dua peserta independen meminta
fitur summarizer — itu masuk future work kami. Satu peserta menemukan
masalah speaker yang intonasinya berubah — persis limitasi diarization
yang sudah kami dokumentasikan."

*(~1.5 menit)*

---

## SLIDE 12 — Limitations (jangan disembunyikan!)

**Yang diucapkan:**

"Kami tutup dengan limitasi, karena kami tahu sistem ini tidak sempurna.
Satu: akurasi sekitar sembilan puluh persen — masih ada salah kata.
Dua: Whisper masih bisa halusinasi di audio sangat noise — kami mitigasi
dengan VAD dan repetition penalty, tapi tidak tereliminasi. Tiga:
diarization drift untuk nada bicara yang berubah drastis. Empat: latency
satu-dua detik inherent dari pendekatan windowed — bukan zero-latency
seperti RNN-T native. Lima: turbo diketahui melemah untuk task
translation — tidak relevan untuk use case kami, tapi kami sadar
batasannya."

**Kenapa slide ini penting:** kelompok yang dibantai biasanya yang
overclaim. Dengan menyebutkan limitasi duluan, dosen tidak punya
amunisi "gotcha" — dan itu menunjukkan maturity engineering.

*(~1 menit)*

---

## SLIDE 13 — Closing

**Yang diucapkan:**

"Sebagai penutup: kami membangun sistem transkripsi real-time pertama
untuk code-switching Indonesia-Inggris yang berjalan offline di hardware
consumer — dengan akurasi terukur, streaming engineering di atas model
non-streaming, dan validasi user nyata. Future work kami jelas: meeting
summarization yang diminta user, dan perbaikan diarization. Terima
kasih — kami siap menjawab pertanyaan."

*(30 detik)*

---

# Aturan Q&A — baca ini sebelum presentasi

1. **Jangan pernah jawab "karena bagus"** — selalu ada angka atau alasan
   desain. Kalau tidak tahu, bilang "itu belum kami evaluasi, Pak" —
   kejujuran tidak bisa dibantai, ngasal bisa.
2. **Satu orang jawab, yang lain jangan motong** — kecuali memang diminta
   menambahkan. Tentukan dulu siapa ahli area mana (orang yang
   presentasikan slide itu yang jawab).
3. **Kalau dosen koreksi kalian** — jangan defensif. "Betul Pak, terima
   kasih koreksinya" lalu jelaskan apa yang kalian tahu. Dosen menghargai
   yang tidak sok tahu.
4. **Rebutan bicara = dibantai**. Latihan transisi antar pembicara
   minimal sekali.
