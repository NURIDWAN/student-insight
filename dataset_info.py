from train import FEATURES, SEMESTER, TARGET

DESCRIPTIONS = {
    "Marital status": "Kode status perkawinan.",
    "Application mode": "Kode jalur pendaftaran.",
    "Application order": "Urutan pilihan saat pendaftaran.",
    "Course": "Kode program studi.",
    "Daytime/evening attendance": "Kode jadwal perkuliahan siang atau malam.",
    "Previous qualification": "Kode kualifikasi pendidikan sebelumnya.",
    "Previous qualification (grade)": "Nilai kualifikasi pendidikan sebelumnya (0–200).",
    "Nacionality": "Kode kewarganegaraan.",
    "Mother's qualification": "Kode kualifikasi pendidikan ibu.",
    "Father's qualification": "Kode kualifikasi pendidikan ayah.",
    "Mother's occupation": "Kode pekerjaan ibu.",
    "Father's occupation": "Kode pekerjaan ayah.",
    "Admission grade": "Nilai masuk (0–200).",
    "Displaced": "Indikator mahasiswa berpindah tempat tinggal.",
    "Educational special needs": "Indikator kebutuhan pendidikan khusus.",
    "Debtor": "Indikator status utang.",
    "Tuition fees up to date": "Indikator pembayaran biaya kuliah sesuai jadwal.",
    "Gender": "Kode gender yang dicatat dataset.",
    "Scholarship holder": "Indikator penerima beasiswa.",
    "Age at enrollment": "Usia dalam tahun saat masuk.",
    "International": "Indikator mahasiswa internasional.",
    "Unemployment rate": "Tingkat pengangguran pada data makroekonomi UCI.",
    "Inflation rate": "Tingkat inflasi pada data makroekonomi UCI.",
    "GDP": "Indikator PDB pada data makroekonomi UCI.",
    TARGET: "Status pada akhir durasi normal studi (Dropout, Enrolled, Graduate).",
}
for term in (1, 2):
    for suffix, description in {
        "credited": "Jumlah unit dengan rekognisi kredit",
        "enrolled": "Jumlah unit terdaftar",
        "evaluations": "Jumlah evaluasi",
        "approved": "Jumlah unit lulus",
        "grade": "Rata-rata nilai (0–20)",
        "without evaluations": "Jumlah unit tanpa evaluasi",
    }.items():
        ordinal = "1st" if term == 1 else "2nd"
        DESCRIPTIONS[f"Curricular units {ordinal} sem ({suffix})"] = f"{description} pada semester {term}."

PLOT_LABELS = {field: spec[0] for field, spec in FEATURES.items()}
PROFILE_FIELDS = [f"{SEMESTER} ({field})" for field in ("enrolled", "approved", "grade")]


def feature_catalog(data):
    return [
        {
            "Kolom UCI": name,
            "Tipe CSV": str(data[name].dtype),
            "Deskripsi": DESCRIPTIONS[name],
            "Kandidat model": "Ya" if name in FEATURES else "—",
        }
        for name in data.columns
    ]
