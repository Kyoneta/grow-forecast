# grow-forecast

Sistem peramalan pergerakan harga dan rezim ekonomi Growtopia (inflasi, netral, deflasi) berbasis machine learning dengan interval ketidakpastian terkalibrasi.

## Rumusan Masalah
Pasar item dan kurs mata uang in-game Growtopia (BGL/DL) memiliki volatilitas tinggi, efek musiman tanggal gajian, serta risiko guncangan eksternal (event dan ban wave). Proyek ini memfokuskan prediksi pada:
1. Arah pergerakan dan pita prediksi terkalibrasi (Rolling Volatility-Scaled Conformal Prediction).
2. Deteksi pergeseran rezim pasar untuk membantu keputusan simpan atau jual secara berbasis data.

## Protokol Evaluasi
Seluruh model dievaluasi secara ketat menggunakan **walk-forward validation** (tanpa acak waktu untuk mencegah data leakage) dan wajib diukur terhadap **Naive Persistence Baseline**.

## Struktur Proyek
- `src/features/`: Rekayasa fitur siklis kalender (`dom_sin`, `dom_cos`), lag, dan rolling volatility.
- `src/models/`: Implementasi baseline dan model utama (Compact Ridge V1 dan kandidat pembanding).
- `src/evaluation/`: Evaluasi out-of-sample dan pengujian cakupan interval conformal.
- `reports/figures/`: Visualisasi diagnostik dan hasil backtest.

## Status Saat Ini
- [x] Inisialisasi struktur proyek dan protokol evaluasi
- [ ] Migrasi pipeline Compact Ridge V1 ke modul `src/`
- [ ] Integrasi skrip inferensi otomatis ke database