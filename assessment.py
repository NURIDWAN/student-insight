"""Shared input validation and inference for single, batch, and scenario assessment."""
import csv
from io import StringIO
from math import isfinite

import pandas as pd

from train import CLASSES, DROPOUT, FEATURES, SEMESTER, aligned_probabilities

MAX_CSV_BYTES = 2 * 1024 * 1024
MAX_BATCH_ROWS = 5_000
PRIORITY = "Prioritas pendampingan"
MONITOR = "Pemantauan rutin"
RISK_LEVELS = [PRIORITY, MONITOR]
ACTIONS = {
    PRIORITY: "Hubungi mahasiswa secara suportif untuk memahami hambatan studi. "
              "Diskusikan opsi seperti tutor, konseling, atau penyesuaian beban bersama dosen wali.",
    MONITOR: "Lanjutkan pemantauan progres dan tawarkan akses ke dukungan akademik. "
             "Tinjau kembali bila nilai atau kelulusan unit menurun.",
}
PROBABILITY_COLUMNS = [f"prob_{name.lower()}" for name in CLASSES]


def validate_inputs(values):
    for field, value in values.items():
        label, minimum, maximum, _ = FEATURES[field]
        if not isfinite(value) or not minimum <= value <= maximum:
            return f"{label} harus berupa angka dalam rentang {minimum:g}–{maximum:g}."
        if isinstance(maximum, int) and value != int(value):
            return f"{label} harus berupa bilangan bulat."

    enrolled = values[f"{SEMESTER} (enrolled)"]
    for suffix in ("approved", "credited", "without evaluations"):
        field = f"{SEMESTER} ({suffix})"
        if values.get(field, 0) > enrolled:
            return f"{FEATURES[field][0]} tidak boleh melebihi unit terdaftar."
    passed, grade = values[f"{SEMESTER} (approved)"], values[f"{SEMESTER} (grade)"]
    if (passed == 0) != (grade == 0):
        return "Gunakan rata-rata 0 jika belum ada unit lulus, dan nilai positif jika ada unit lulus."
    return None


def probability_model(artifact):
    probability_estimator = artifact["probability_estimator"]
    return artifact["estimator"] if probability_estimator is None else probability_estimator


def assess(artifact, frame):
    report = artifact["report"]
    frame = frame.loc[:, report["features"]]
    predicted = artifact["estimator"].predict(frame)
    probabilities = aligned_probabilities(probability_model(artifact), frame)
    threshold = report["risk"]["threshold"]
    levels = probabilities[DROPOUT].ge(threshold).map({True: PRIORITY, False: MONITOR})
    probabilities.columns = PROBABILITY_COLUMNS
    return frame.assign(
        prediksi=predicted,
        **probabilities,
        indikator_risiko=levels,
        ambang_dropout=threshold,
        rekomendasi=levels.map(ACTIONS),
    )


class BatchInputError(ValueError):
    def __init__(self, message, issues=()):
        super().__init__(message)
        self.issues = list(issues)


def read_batch(payload, columns):
    if not payload or len(payload) > MAX_CSV_BYTES:
        raise BatchInputError("CSV harus berisi data dan berukuran maksimal 2 MB.")
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise BatchInputError("Simpan CSV dalam encoding UTF-8.") from error

    try:
        first = text.splitlines()[0]
        options = [list(csv.reader([first], delimiter=separator))[0] for separator in (",", ";")]
        separator = (",", ";")[max(range(2), key=lambda i: sum(name.strip() in columns for name in options[i]))]
        reader = csv.reader(StringIO(text, newline=""), delimiter=separator, strict=True)
        headers = [name.strip() for name in next(reader)]
        if any(not name for name in headers) or len(set(headers)) != len(headers):
            raise BatchInputError("Header CSV harus terisi dan unik.")
        missing = [field for field in columns if field not in headers]
        if missing:
            raise BatchInputError("Kolom wajib belum lengkap.", missing)
        positions = {field: headers.index(field) for field in columns}
        records, rows, issues = [], [], []
        invalid = 0
        count = 0
        for raw in reader:
            if not raw or (len(raw) == 1 and not raw[0].strip()):
                continue
            count += 1
            if count > MAX_BATCH_ROWS:
                raise BatchInputError(f"CSV maksimal {MAX_BATCH_ROWS:,} baris data.")
            row_number = reader.line_num
            message = None
            record = {}
            if len(raw) != len(headers):
                message = "Jumlah sel berbeda dari jumlah header."
            else:
                for field, index in positions.items():
                    try:
                        record[field] = float(raw[index])
                    except ValueError:
                        message = f"{FEATURES[field][0]} harus diisi dengan angka. Gunakan titik untuk desimal."
                        break
                if message is None:
                    message = validate_inputs(record)
            if message:
                invalid += 1
                if len(issues) < 20:
                    issues.append(f"Baris {row_number} · {message}")
            else:
                records.append(record)
                rows.append(row_number)
    except (csv.Error, IndexError, StopIteration) as error:
        raise BatchInputError("Struktur CSV tidak dapat dibaca. Gunakan template sebagai acuan.") from error

    if invalid:
        raise BatchInputError(f"{invalid} baris gagal validasi. Perbaiki CSV, lalu unggah ulang.", issues)
    if not records:
        raise BatchInputError("CSV tidak berisi baris data.")
    extra = [name for name in headers if name not in positions]
    return pd.DataFrame(records, columns=columns, index=pd.Index(rows, name="baris_csv")), extra


def csv_bytes(frame, *, index=False):
    return frame.to_csv(index=index).encode("utf-8-sig")
