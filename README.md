# StudentInsight

StudentInsight adalah **Academic Early Warning System** untuk simulasi pendampingan mahasiswa. Aplikasi Streamlit memperkirakan status **Dropout**, **Enrolled**, atau **Graduate** dengan catatan akademik yang tersedia hingga akhir semester pertama. Probabilitas Dropout juga dipakai untuk menandai prioritas peninjauan oleh dosen wali.

## Menjalankan lokal

Jalankan dari direktori proyek dengan Python 3.14.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Buka [http://localhost:8501](http://localhost:8501). Aplikasi memuat pipeline dan laporan yang sudah dilatih dari `models/best_model.pkl`. Gunakan artefak pickle dari sumber yang tepercaya. Jalankan `python train.py` untuk meregenerasinya setelah mengubah data atau konfigurasi model. Training, pencarian parameter, kurva evaluasi, dan ringkasan SHAP global dikerjakan secara offline.

## Alur aplikasi

| Bagian | Isi |
| --- | --- |
| Dashboard | Distribusi kelas, ambang pendampingan, perbandingan CV, ringkasan model |
| Asesmen Risiko | Probabilitas tiga kelas, indikator prioritas, rekomendasi, SHAP individual, dan ekspor CSV |
| Prediksi Batch | Template CSV, pemeriksaan kolom dan nilai, tabel hasil, filter risiko, dan ekspor CSV sesuai filter |
| Analisis What-if | Perbandingan atribut sebelum dan sesudah, perubahan probabilitas Dropout dalam poin persentase, dan ekspor CSV |
| Penjelasan Model | Rata-rata kontribusi absolut SHAP per fitur untuk setiap kelas |
| Dataset, EDA, Preprocessing | Metadata, kualitas data, tiga partisi, dan grafik Plotly dengan filter status, unit terdaftar, dan nilai masuk |
| Evaluasi Model | Tuning, perbandingan algoritma, ROC/AUC multiclass One-vs-Rest, confusion matrix, classification report, dan evaluasi ambang |
| Tentang | Tujuan, metodologi, batas penerapan, sumber, dan identitas kelompok |

### Format batch

Unduh template dari halaman **Prediksi Batch** untuk mendapatkan nama kolom yang persis sama dengan fitur model. Gunakan UTF-8, pemisah koma atau titik koma, dan titik sebagai tanda desimal. Batasnya 2 MB dan 5.000 baris data. Sel kosong, nonnumerik, nilai di luar rentang, unit pecahan, atau hubungan catatan akademik yang tidak konsisten menghasilkan pesan validasi. Perbaiki semua baris yang dilaporkan sebelum memproses ulang.

Gunakan nomor baris CSV untuk mencocokkan hasil dengan sumber. Unggah data akademik tanpa nama, NIM, atau pengenal pribadi. Kolom tambahan tidak digunakan dan dikeluarkan dari hasil. Data batch diproses di memori per sesi. Skor dan rekomendasi memakai pipeline serta ambang yang sama dengan asesmen individual dan what-if.

### Ekspor

Hasil individual, batch terfilter, skenario what-if, dan ringkasan SHAP dapat diunduh dalam CSV. Halaman **Evaluasi Model** menyediakan CSV perbandingan holdout dan JSON lengkap yang mencakup skor fold, parameter dan hasil pencarian, kurva ROC, classification report, confusion matrix, serta evaluasi ambang.

## Data, tuning, dan evaluasi

CSV lokal identik dengan sumber UCI. Terdapat 4.424 mahasiswa, 36 fitur asal, dan satu target. Kandidat model memakai empat atau delapan fitur nilai dan catatan akademik. Target, semester kedua, dan atribut demografis atau ekonomi tidak menjadi prediktor.

Split stratifikasi dengan seed 42 menghasilkan **2.831 baris latih**, **708 validasi ambang**, dan **885 uji**. Imputasi median dipelajari di setiap fold latih. SVM dan regresi logistik juga menggunakan StandardScaler. GridSearchCV membandingkan konfigurasi SVM, Decision Tree, Random Forest, dan Gaussian Naive Bayes menggunakan lima fold stratifikasi. Model dan fitur dipilih dengan F1-macro CV. Algoritma eksperimen sebelumnya tetap tersedia sebagai pembanding. Probabilitas SVM untuk ROC berasal dari kalibrasi internal di bagian latih, sedangkan label SVM berasal dari estimator yang dituning.

| Algoritma | F1-macro CV | Akurasi uji | F1-macro uji | Macro AUC OvR |
| --- | ---: | ---: | ---: | ---: |
| **Random Forest** | 0,6248 | 66,78% | 0,6231 | 0,8196 |
| SVM | 0,6236 | 65,99% | 0,6229 | 0,8096 |
| Regresi logistik berbobot | 0,6146 | 68,14% | 0,6321 | 0,8197 |
| Histogram gradient boosting berbobot | 0,6103 | 66,33% | 0,6044 | 0,8113 |
| Decision Tree | 0,5972 | 64,52% | 0,6034 | 0,8033 |
| Regresi logistik | 0,5410 | 70,85% | 0,5570 | 0,8247 |
| Gaussian Naive Bayes | 0,5300 | 65,08% | 0,5451 | 0,7808 |
| Dummy (kelas mayoritas) | 0,2220 | 49,94% | 0,2221 | 0,5000 |

Random Forest berbobot dengan delapan fitur, maksimum kedalaman 10, dan minimum 8 sampel per daun dipilih berdasarkan F1-macro CV. Diagnosis global SHAP dihitung pada sampel tetap 80 baris validasi. Untuk asesmen individual, TreeSHAP menjelaskan probabilitas Dropout dalam poin persentase. Uji penjumlahan memeriksa bahwa probabilitas dasar ditambah kontribusi fitur sama dengan keluaran model.

### Ambang Dropout

Ambang **25%** memaksimalkan F2 dari kandidat 5%–95% pada data validasi. F2 memberi bobot lebih besar pada recall. Ambang terpilih dibekukan sebelum pengukuran uji. Kategori **Prioritas pendampingan** berlaku jika skor mencapai ambang, sedangkan kategori **Pemantauan rutin** berlaku di bawahnya.

| Partisi | Precision | Recall | F2 | Ditandai | Dropout terdeteksi | Positif palsu |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validasi | 60,6% | 85,5% | 0,790 | 320 | 194 dari 227 | 126 |
| Uji | 59,2% | 79,2% | 0,742 | 380 | 225 dari 284 | 155 |

### Batas penerapan

Data historis berasal dari satu institusi di Portugal. Partisi uji juga digunakan pada versi sebelumnya, sehingga skor ini merupakan evaluasi internal dan belum menjadi bukti generalisasi prospektif. Probabilitas Random Forest belum dikalibrasi secara terpisah. Kesetaraan hasil antarkelompok dan performa di kampus lain belum diuji. SHAP menjelaskan skor model dan what-if memperkirakan respons model terhadap perubahan input. Dampak nyata intervensi belum diukur. Rekomendasi didasarkan pada indikator risiko akademik, dengan peninjauan manusia sebelum tindak lanjut.

## Notebook dan pengujian

[Notebook analisis](notebooks/analysis.ipynb) memakai kode eksperimen yang sama dengan training, menjalankan seluruh tahapan dari pemahaman masalah hingga deployment, dan membandingkan hasilnya dengan artefak aplikasi.

```bash
python -m pip install -r requirements-notebook.txt
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 notebooks/analysis.ipynb
python -m unittest discover -s tests
```

## Deploy gratis ke Streamlit Community Cloud

1. Unggah source, `data/data.csv`, `models/best_model.pkl`, `.streamlit/config.toml`, notebook, dan dependency ke repository GitHub. Virtual environment dan secrets lokal masuk `.gitignore`.
2. Di [Streamlit Community Cloud](https://share.streamlit.io/), pilih **Create app**, lalu tentukan repository dan branch.
3. Isi **Main file path** dengan `app.py` dan pilih **Python 3.14** pada **Advanced settings**. Gunakan `requirements.txt` yang tersedia. Jupyter hanya dipakai di lingkungan notebook.
4. Setelah deployment, buka dashboard, jalankan satu asesmen termasuk SHAP, dan coba unggah template batch. [Panduan deployment Streamlit](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

## Sumber data

Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). *Predict Students’ Dropout and Academic Success*. UCI Machine Learning Repository. [Dataset dan lisensi CC BY 4.0](https://doi.org/10.24432/C5MC89).

## Identitas kelompok

| Isian | Identitas |
| --- | --- |
| Kelompok dan kelas | [Isi nama kelompok dan kelas] |
| Anggota dan NIM | [Isi nama dan NIM setiap anggota] |
| Dosen pengampu | [Isi nama dosen] |
