# Taman Sains Tata Surya (Tugas Besar Grafika Komputer, Pilihan 3)

Scene 3D interaktif dengan Python, NumPy, dan Matplotlib: Matahari, Bumi, Bulan, Mars (planet tambahan),
satelit buatan, dan wahana pengamat, lengkap dengan lintasan orbit dan penanda sumbu rotasi.

## Menjalankan
    pip install numpy matplotlib      # butuh backend GUI (Tkinter / PyQt)
    python taman_tata_surya.py                  # aplikasi interaktif
    python taman_tata_surya.py --test           # 14 uji otomatis (tabel lulus/gagal)
    python taman_tata_surya.py --dokumentasi    # hierarki objek + nilai transformasi dua keadaan
    python taman_tata_surya.py --bukti          # simpan gambar, hasil_uji.md, dokumentasi ke ./bukti

## Kontrol
| Aksi | Tombol / pintasan |
|---|---|
| Orbit kamera / zoom | Mouse kiri (seret) / mouse kanan (seret) atau slider Zoom |
| Jeda / lanjut | Spasi |
| Ulang waktu | T |
| Reset tampilan awal | R |
| Proyeksi perspektif / ortografis | P |
| Cahaya Matahari / Studio | L |
| Lintasan / sumbu / label | O / A / N |
| Kecepatan | + / - atau slider |
| Tampilan atas / samping / serong | 1 / 2 / 3 |

## Pemetaan ke spesifikasi
- **Enam objek utama**: Matahari, Bumi, Bulan, Mars, satelit, wahana. Tiga objek majemuk: sistem Bumi, satelit, wahana.
- **Primitif**: bola, balok, silinder, kerucut.
- **Hierarki**: `OrbitBumi -> SistemBumi -> {KemiringanBumi -> Bumi, KemiringanOrbitBulan -> OrbitBulan -> Bulan, ...}`.
  Rotasi Bumi tidak memutar orbit Bulan, tetapi orbit Bumi membawa seluruh sistem. Diagram lengkap ada di docstring kode.
- **Transformasi**: translasi, rotasi, skala, dan titik poros (`T.T(pivot).R.T(-pivot).S`). Panel surya berayun pada engselnya.
- **Kamera**: orbit mouse, dua proyeksi, reset, tiga tampilan preset.
- **Animasi**: berulang, bisa dijeda, langkah tetap 1/25 detik x kecepatan. Kontrol keadaan: mode cahaya (Matahari / Studio).
- **Cahaya**: arsiran Lambert dengan lampu titik di Matahari. Sisi malam hanya mendapat cahaya lingkungan. Bayangan antarbenda tidak disimulasikan (keterbatasan).

## Skala & periode yang disederhanakan
Ukuran dan jarak tidak sesuai skala nyata, dan orbit dibuat lingkaran. 1 tahun Bumi = 36 dtk, 1 rotasi Bumi = 2 dtk,
1 revolusi Bulan = 3 dtk, Mars = 67,7 dtk.
